; native_tcp.asm — Host unit test for bare-metal net/tcp.inc hardening (M3)
; and RFC 793 wrapped 32-bit ACK validation:
;   1. Out-of-window RST is silently ignored; in-window non-exact RST elicits
;      a challenge ACK without closing; exact-seq RST closes the TCB.
;   2. SYN on an active ESTABLISHED TCB does NOT clobber the TCB (sends
;      challenge ACK instead).
;   3. Future ACK (SEG.ACK > SND.NXT) is rejected without dropping unacked TX
;      bytes or zeroing SND.WND; valid partial ACK slides window cleanly.
;   4. Busy HTTP callback slot (TCB_F_IN_HTTP) cannot be stolen by tcp_alloc_conn
;      even after 32 SYNs or a valid RST while http_try_handle is active.
;   5. ISN generation mixes entropy across upper bits (not just raw low rdtsc).
;   6. ACKs across the 2^31 signed 32-bit boundary (0x7fffff00..0x80000020):
;      future ACK > snd_nxt is dropped with dup ACK, in-range ACKs slide cleanly.
;
; Exits 0 on success, else the failing check number (1-based).
bits 64
default rel
global _start

%macro say 1+
%endmacro
%macro field 2+
%endmacro
%macro reserve_align 1
    alignb %1
%endmacro

%define IP_PROTO_TCP        6
%define OUR_IP              0x7244a8c0  ; 192.168.68.114 (NBO)
%define PEER_IP             0x0a44a8c0  ; 192.168.68.10  (NBO)
%define PEER_PORT           42000

section .text
%include "net/tcp.inc"

%assign req_n 0
%macro require 1
    %assign req_n req_n+1
    %1 %%ok
    mov edi,req_n
    mov eax,60
    syscall
%%ok:
%endmacro

; ----------------------------------------------------------------------------
; Minimal RFC 1071 pseudo-header checksum matching ipv4_icmp.inc
; net_pseudo_cksum(edi=src_ip, esi=dst_ip, dl=proto, rcx=seg, r8d=len) -> ax
; ----------------------------------------------------------------------------
net_cksum_add:
    push rcx
    push rdx
    push rdi
    mov ecx,esi
    shr ecx,1
    jz .tail
.lp:
    movzx edx,word [rdi]
    add eax,edx
    add rdi,2
    dec ecx
    jnz .lp
.tail:
    test esi,1
    jz .done
    movzx edx,byte [rdi]
    add eax,edx
.done:
    pop rdi
    pop rdx
    pop rcx
    ret

net_cksum_finish:
    push rdx
    mov edx,eax
    shr edx,16
    and eax,0xffff
    add eax,edx
    mov edx,eax
    shr edx,16
    add eax,edx
    not ax
    and eax,0xffff
    pop rdx
    ret

net_pseudo_cksum:
    sub rsp,16
    mov [rsp+0],edi
    mov [rsp+4],esi
    mov byte [rsp+8],0
    mov [rsp+9],dl
    mov eax,r8d
    rol ax,8
    mov [rsp+10],ax
    xor eax,eax
    mov rdi,rsp
    mov esi,12
    call net_cksum_add
    mov rdi,rcx
    mov esi,r8d
    call net_cksum_add
    call net_cksum_finish
    add rsp,16
    ret

; ----------------------------------------------------------------------------
; send_rx_seg(edi=src_ip, esi=src_port, edx=seq, ecx=ack, r8b=flags,
;             r9d=wnd, [rsp+8]=payload_ptr, [rsp+16]=payload_len)
; Builds a valid TCP segment with correct checksum and calls net_tcp_rx.
; ----------------------------------------------------------------------------
send_rx_seg:
    push rbp
    mov rbp,rsp
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi                        ; src_ip
    mov r13,[rbp+16]                    ; payload_ptr
    mov r14d,[rbp+24]                   ; payload_len
    lea rbx,[rx_seg_buf]
    mov eax,esi
    rol ax,8
    mov [rbx+0],ax                      ; src_port (BE)
    mov eax,TCP_LISTEN_PORT
    rol ax,8
    mov [rbx+2],ax                      ; dst_port = 8080 (BE)
    mov eax,edx
    bswap eax
    mov [rbx+4],eax                     ; seq (BE)
    mov eax,ecx
    bswap eax
    mov [rbx+8],eax                     ; ack (BE)
    mov byte [rbx+12],0x50              ; doff = 5 (20B)
    mov [rbx+13],r8b                    ; flags
    mov eax,r9d
    rol ax,8
    mov [rbx+14],ax                     ; window (BE)
    mov word [rbx+16],0                 ; checksum
    mov word [rbx+18],0                 ; urgent
    test r14d,r14d
    jz .ck
    lea rdi,[rbx+20]
    mov rsi,r13
    mov ecx,r14d
    rep movsb
.ck:
    lea r8d,[r14d+20]
    mov edi,r12d
    mov esi,[net_ip]
    mov dl,IP_PROTO_TCP
    mov rcx,rbx
    call net_pseudo_cksum
    mov [rbx+16],ax

    mov edi,r12d
    mov rsi,rbx
    lea edx,[r14d+20]
    call net_tcp_rx
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; Helper: open_established(edi=src_ip, esi=src_port, edx=peer_isn) -> rax=tcb
open_established:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx

    mov dword [tx_count],0
    ; 1. SYN
    mov edi,r12d
    mov esi,r13d
    mov edx,r14d
    xor ecx,ecx
    mov r8b,TCP_SYN
    mov r9d,16384
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16

    mov edi,r12d
    mov esi,r13d
    call tcp_find_conn
    test rax,rax
    require jnz
    mov rbx,rax
    cmp byte [rbx+TCB_STATE],TCP_SYN_RCVD
    require je

    ; 2. ACK completing 3-way handshake
    mov edi,r12d
    mov esi,r13d
    lea edx,[r14d+1]
    mov ecx,[rbx+TCB_SND_NXT]
    mov r8b,TCP_ACK
    mov r9d,16384
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16

    cmp byte [rbx+TCB_STATE],TCP_ESTABLISHED
    require je
    mov rax,rbx
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; _start
; ----------------------------------------------------------------------------
_start:
    cld
    mov dword [net_ip],OUR_IP
    mov dword [fake_now_ms],1000
    call net_tcp_init

    ; ========================================================================
    ; TEST 1: Sequence-validated RST (RFC 5961)
    ; ========================================================================
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,0x10000000
    call open_established
    mov r12,rax                         ; r12 = tcb

    ; 1a. Out-of-window RST (seq = rcv_nxt + 50000): must NOT close, no TX
    mov dword [tx_count],0
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,[r12+TCB_RCV_NXT]
    add edx,50000
    xor ecx,ecx
    mov r8b,TCP_RST
    mov r9d,16384
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16
    cmp byte [r12+TCB_STATE],TCP_ESTABLISHED
    require je
    cmp dword [tx_count],0
    require je

    ; 1b. In-window non-exact RST (seq = rcv_nxt + 10): must NOT close, sends challenge ACK
    mov dword [tx_count],0
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,[r12+TCB_RCV_NXT]
    add edx,10
    xor ecx,ecx
    mov r8b,TCP_RST
    mov r9d,16384
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16
    cmp byte [r12+TCB_STATE],TCP_ESTABLISHED
    require je
    cmp dword [tx_count],1
    require je
    cmp byte [last_tx_flags],TCP_ACK
    require je

    ; 1c. Exact-seq RST (seq == rcv_nxt): MUST close slot
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,[r12+TCB_RCV_NXT]
    xor ecx,ecx
    mov r8b,TCP_RST
    mov r9d,16384
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16
    cmp byte [r12+TCB_STATE],TCP_CLOSED
    require je

    ; ========================================================================
    ; TEST 2: SYN on active ESTABLISHED TCB must NOT clobber state
    ; ========================================================================
    call net_tcp_init
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,0x20000000
    call open_established
    mov r12,rax

    ; Send 8 bytes of RX payload so TCB_RX_LEN == 8
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,[r12+TCB_RCV_NXT]
    mov ecx,[r12+TCB_SND_NXT]
    mov r8b,(TCP_ACK | TCP_PSH)
    mov r9d,16384
    push qword 8
    lea rax,[sample_payload]
    push rax
    call send_rx_seg
    add rsp,16
    cmp dword [r12+TCB_RX_LEN],8
    require je

    mov r13d,[r12+TCB_SND_UNA]
    mov r14d,[r12+TCB_RCV_NXT]

    ; Now attacker sends a spoofed SYN with the same (PEER_IP, PEER_PORT)
    mov dword [tx_count],0
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,0x99990000
    xor ecx,ecx
    mov r8b,TCP_SYN
    mov r9d,16384
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16

    ; TCB MUST remain ESTABLISHED with untouched RX_LEN / SND_UNA / RCV_NXT
    cmp byte [r12+TCB_STATE],TCP_ESTABLISHED
    require je
    cmp dword [r12+TCB_RX_LEN],8
    require je
    cmp [r12+TCB_SND_UNA],r13d
    require je
    cmp [r12+TCB_RCV_NXT],r14d
    require je
    ; And a challenge ACK (not SYN|ACK!) must have been transmitted
    cmp dword [tx_count],1
    require je
    cmp byte [last_tx_flags],TCP_ACK
    require je

    ; ========================================================================
    ; TEST 3: Future ACK (SEG.ACK > SND.NXT) must NOT drop unacked TX data
    ; ========================================================================
    mov rdi,r12
    lea rsi,[tx_payload_100]
    mov edx,100
    call tcp_send
    cmp eax,1
    require je
    cmp dword [r12+TCB_TX_UNACKED],100
    require je

    mov r13d,[r12+TCB_SND_UNA]          ; original snd_una
    mov r14d,[r12+TCB_SND_WND]          ; original snd_wnd

    ; Spoofed future ACK: ack = snd_una + 5000 (>> snd_nxt), wnd = 0
    mov dword [tx_count],0
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,[r12+TCB_RCV_NXT]
    lea ecx,[r13d+5000]
    mov r8b,TCP_ACK
    xor r9d,r9d                         ; malicious zero window
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16

    ; Unacked TX buffer, SND_UNA, and SND_WND MUST be completely intact!
    cmp dword [r12+TCB_TX_UNACKED],100
    require je
    cmp [r12+TCB_SND_UNA],r13d
    require je
    cmp [r12+TCB_SND_WND],r14d
    require je
    cmp dword [tx_count],1
    require je
    cmp byte [last_tx_flags],TCP_ACK
    require je

    ; Now send a legitimate partial ACK for 40 bytes with wnd=8192
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,[r12+TCB_RCV_NXT]
    lea ecx,[r13d+40]
    mov r8b,TCP_ACK
    mov r9d,8192
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16

    cmp dword [r12+TCB_TX_UNACKED],60
    require je
    lea eax,[r13d+40]
    cmp [r12+TCB_SND_UNA],eax
    require je
    cmp dword [r12+TCB_SND_WND],8192
    require je

    ; ========================================================================
    ; TEST 4: Busy HTTP slot protection during http_try_handle callback
    ; ========================================================================
    call net_tcp_init
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,0x30000000
    call open_established
    mov r12,rax

    ; Deliver HTTP bytes + FIN (slot enters CLOSE_WAIT with RX_LEN > 0)
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,[r12+TCB_RCV_NXT]
    mov ecx,[r12+TCB_SND_NXT]
    mov r8b,(TCP_ACK | TCP_PSH | TCP_FIN)
    mov r9d,16384
    push qword 8
    lea rax,[sample_payload]
    push rax
    call send_rx_seg
    add rsp,16
    cmp byte [r12+TCB_STATE],TCP_CLOSE_WAIT
    require je

    ; Dispatch HTTP: inside http_try_handle, our stub sends exact-seq RST +
    ; 33 SYNs from other ports to force full table eviction, and asserts r12
    ; is NEVER returned by tcp_alloc_conn / overwritten while callback runs!
    mov qword [busy_tcb_expected],r12
    mov dword [busy_cb_ran],0
    mov dword [busy_tcb_stolen],0
    call net_tcp_dispatch_http
    cmp dword [busy_cb_ran],1
    require je
    cmp dword [busy_tcb_stolen],0
    require je

    ; After http_try_handle returned, slot is closed and free to be allocated
    mov byte [r12+TCB_STATE],TCP_CLOSED
    call tcp_alloc_conn
    cmp rax,r12
    require je

    ; ========================================================================
    ; TEST 5: Non-predictable ISN (upper 16 bits must vary across consecutive SYNs)
    ; ========================================================================
    call net_tcp_init
    xor r13d,r13d                       ; prev ISN
    xor r14d,r14d                       ; OR of ((isn ^ prev) >> 16)
    xor r15d,r15d                       ; loop idx 0..7
.isn_lp:
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,0x40000000
    xor ecx,ecx
    mov r8b,TCP_SYN
    mov r9d,16384
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16

    mov edi,PEER_IP
    mov esi,PEER_PORT
    call tcp_find_conn
    test rax,rax
    require jnz
    mov r12,rax
    mov eax,[r12+TCB_SND_UNA]
    test r15d,r15d
    jz .isn_first
    cmp eax,r13d
    require jne
    mov ecx,eax
    xor ecx,r13d
    shr ecx,16
    or r14d,ecx
.isn_first:
    mov r13d,eax
    mov rdi,r12
    call tcp_close_slot
    inc r15d
    cmp r15d,8
    jb .isn_lp

    ; Count bits set in r14d (upper 16 bits that changed across 7 consecutive pairs)
    xor ecx,ecx
.pop_lp:
    test r14d,r14d
    jz .pop_done
    mov eax,r14d
    and eax,1
    add ecx,eax
    shr r14d,1
    jmp .pop_lp
.pop_done:
    cmp ecx,4
    require jae

    ; ========================================================================
    ; TEST 6: Wrapped 32-bit sequence ACKs across the 2^31 signed boundary
    ;         (0x7fffff00..0x80000020 in flight, matching upstream #521)
    ; ========================================================================
    call net_tcp_init
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,0x50000000
    call open_established
    mov r12,rax
    mov dword [r12+TCB_SND_UNA],0x7fffff00
    mov dword [r12+TCB_SND_NXT],0x80000020
    mov dword [r12+TCB_TX_UNACKED],0x120
    mov dword [r12+TCB_SND_WND],65535

    ; ack 0x80000030 > snd_nxt: ignored, answered with one ACK
    mov dword [tx_count],0
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,[r12+TCB_RCV_NXT]
    mov ecx,0x80000030
    mov r8b,TCP_ACK
    mov r9d,65535
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16
    cmp dword [r12+TCB_TX_UNACKED],0x120
    require je
    cmp dword [r12+TCB_SND_UNA],0x7fffff00
    require je
    cmp dword [tx_count],1
    require je

    ; ack 0x7ffffff0: 0xf0 bytes acknowledged, nothing sent
    mov dword [tx_count],0
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,[r12+TCB_RCV_NXT]
    mov ecx,0x7ffffff0
    mov r8b,TCP_ACK
    mov r9d,65535
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16
    cmp dword [r12+TCB_TX_UNACKED],0x30
    require je
    cmp dword [r12+TCB_SND_UNA],0x7ffffff0
    require je
    cmp dword [tx_count],0
    require je

    ; ack 0x80000010 (past 2^31): 0x20 more acknowledged
    mov dword [tx_count],0
    mov edi,PEER_IP
    mov esi,PEER_PORT
    mov edx,[r12+TCB_RCV_NXT]
    mov ecx,0x80000010
    mov r8b,TCP_ACK
    mov r9d,65535
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16
    cmp dword [r12+TCB_TX_UNACKED],0x10
    require je
    cmp dword [r12+TCB_SND_UNA],0x80000010
    require je
    cmp dword [tx_count],0
    require je

    xor edi,edi
    mov eax,60
    syscall

; ----------------------------------------------------------------------------
; Stubs for tcp.inc externals
; ----------------------------------------------------------------------------
net_now_ms:
    mov eax,[fake_now_ms]
    ret

net_poll_rx_only:
    ret

; net_ipv4_send(edi=dst_ip, esi=proto, rdx=seg, ecx=len, r8d=flags) -> eax=1
net_ipv4_send:
    inc dword [tx_count]
    cmp ecx,20
    jb .ok
    mov al,[rdx+13]
    mov [last_tx_flags],al
.ok:
    mov eax,1
    ret

; http_try_handle(rdi=tcb) -> eax=1
; Verifies busy-slot protection by closing the slot with exact-seq RST and
; flooding 33 SYNs from other ports while inside the callback!
http_try_handle:
    push rbx
    push r12
    mov rbx,rdi
    mov dword [busy_cb_ran],1
    ; Send exact-seq RST to close rbx while we are inside http_try_handle
    mov edi,[rbx+TCB_RIP]
    movzx esi,word [rbx+TCB_RPORT]
    mov edx,[rbx+TCB_RCV_NXT]
    xor ecx,ecx
    mov r8b,TCP_RST
    mov r9d,16384
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16
    ; Flood 33 SYNs from ports 50000..50032
    mov r12d,50000
.flood:
    mov edi,PEER_IP
    mov esi,r12d
    mov edx,0x55000000
    add edx,r12d
    xor ecx,ecx
    mov r8b,TCP_SYN
    mov r9d,16384
    push qword 0
    push qword 0
    call send_rx_seg
    add rsp,16
    ; Did any SYN steal our busy slot rbx?
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .still_safe
    mov dword [busy_tcb_stolen],1
.still_safe:
    inc r12d
    cmp r12d,50033
    jb .flood
    mov eax,1
    pop r12
    pop rbx
    ret

section .data
sample_payload: db "GET / OK"
tx_payload_100: times 100 db 'A'

section .bss
alignb 8
%include "net/net_state.inc"
fake_now_ms:        resd 1
tx_count:           resd 1
last_tx_flags:      resb 1
alignb 8
busy_tcb_expected:  resq 1
busy_cb_ran:        resd 1
busy_tcb_stolen:    resd 1
rx_seg_buf:         resb 2048
