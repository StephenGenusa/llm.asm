; ============================================================================
; net/dns.inc - DNS stub resolver: one A query at a time, over UDP.
;
; Needs NET_DNS defined before net/udp_dhcp.inc and net/net_state.inc: that
; hands UDP from port 53 to net_dns_rx and keeps the DNS server DHCP offers
; (option 6) in [net_dns]. Without a DHCP server the gateway is asked.
;
; dns_resolve(rdi = name, esi = length) -> eax = DNS_* code, edx = IPv4
;     address (NBO) when eax is DNS_OK. A dotted-quad name is returned as it
;     is, without a query. Blocks for up to DNS_TRIES * DNS_TRY_MS.
; net_parse_ipv4(rdi = text, esi = length) -> eax = 1 and edx = address
;     (NBO) / eax = 0 when the text is not exactly a dotted quad.
; dns_build_query(rdi = name, esi = length, rdx = out, ecx = id)
;     -> eax = message length (at most 271) / 0 when it is not a host name.
; dns_parse_reply(rdi = message, esi = length, edx = id) -> eax = DNS_* code,
;     edx = the first A record's address when eax is DNS_OK.
; ============================================================================

%define DNS_OK          0
%define DNS_E_NAME      1               ; not a host name
%define DNS_E_TIMEOUT   2               ; no reply
%define DNS_E_NXDOMAIN  3               ; the server says there is no such name
%define DNS_E_NOADDR    4               ; a reply without an IPv4 address
%define DNS_E_SERVER    5               ; the server refused or failed
%define DNS_E_BAD       6               ; malformed, or not the reply to our query
%define DNS_E_NOSERVER  7               ; no DNS server and no gateway
%define DNS_E_DOWN      8               ; the link is down

%ifndef DNS_TRIES
%define DNS_TRIES       3
%endif
%ifndef DNS_TRY_MS
%define DNS_TRY_MS      2000
%endif
%define DNS_PORT        53
%define DNS_IDLE        0
%define DNS_WAITING     1
%define DNS_DONE        2

net_parse_ipv4:
    push rbx
    xor edx,edx                         ; the address so far
    xor ecx,ecx                         ; octets done
.octet:
    xor eax,eax                         ; value
    xor r9d,r9d                         ; digits
.digit:
    test esi,esi
    jz .end_octet
    movzx ebx,byte [rdi]
    sub ebx,'0'
    cmp ebx,9
    ja .end_octet
    inc r9d
    cmp r9d,3
    ja .no
    imul eax,eax,10
    add eax,ebx
    inc rdi
    dec esi
    jmp .digit
.end_octet:
    test r9d,r9d
    jz .no
    cmp eax,255
    ja .no
    shl eax,24
    shr edx,8
    or edx,eax                          ; the first octet ends up in the low byte
    inc ecx
    cmp ecx,4
    je .last
    test esi,esi
    jz .no
    cmp byte [rdi],'.'
    jne .no
    inc rdi
    dec esi
    jmp .octet
.last:
    test esi,esi
    jnz .no
    mov eax,1
    pop rbx
    ret
.no:
    xor eax,eax
    pop rbx
    ret

; Labels of 1 to 63 letters, digits, '-' and '_', 253 bytes in all; one
; trailing dot is allowed.
dns_build_query:
    mov r8,rdx                          ; out
    test esi,esi
    jz .bad
    lea eax,[esi-1]
    cmp byte [rdi+rax],'.'
    jne .len
    dec esi
    jz .bad
.len:
    cmp esi,253
    ja .bad
    mov eax,ecx
    rol ax,8
    mov [r8],ax                         ; id
    mov word [r8+2],0x0001              ; flags 01 00: recursion desired
    mov word [r8+4],0x0100              ; one question
    mov word [r8+6],0
    mov dword [r8+8],0
    lea r9,[r8+12]                      ; the current label's length byte
    lea r10,[r9+1]                      ; write cursor
    xor r11d,r11d                       ; the current label's length
.ch:
    test esi,esi
    jz .end
    movzx eax,byte [rdi]
    inc rdi
    dec esi
    cmp al,'.'
    je .dot
    cmp al,'-'
    je .ok
    cmp al,'_'
    je .ok
    lea edx,[eax-'0']
    cmp edx,9
    jbe .ok
    mov edx,eax
    or edx,0x20
    sub edx,'a'
    cmp edx,25
    ja .bad
.ok:
    inc r11d
    cmp r11d,63
    ja .bad
    mov [r10],al
    inc r10
    jmp .ch
.dot:
    test r11d,r11d
    jz .bad
    mov [r9],r11b
    mov r9,r10
    inc r10
    xor r11d,r11d
    jmp .ch
.end:
    test r11d,r11d
    jz .bad
    mov [r9],r11b
    mov byte [r10],0                    ; root
    mov dword [r10+1],0x01000100        ; type A, class IN
    lea rax,[r10+5]
    sub rax,r8
    ret
.bad:
    xor eax,eax
    ret

; dns_skip_name: r8 = message, r9d = length, ecx = offset of a name
;     -> eax = 1 and ecx = the offset after it / eax = 0. A compression
;     pointer ends a name, so nothing is followed.
dns_skip_name:
    cmp ecx,r9d
    jae .bad
    movzx eax,byte [r8+rcx]
    test eax,eax
    jz .root
    cmp eax,0xc0
    jae .ptr
    cmp eax,63
    ja .bad                             ; reserved label types
    lea ecx,[ecx+eax+1]
    jmp dns_skip_name
.root:
    inc ecx
    mov eax,1
    ret
.ptr:
    add ecx,2
    cmp ecx,r9d
    ja .bad
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

dns_parse_reply:
    mov r8,rdi
    mov r9d,esi
    cmp r9d,12
    jb .bad
    movzx eax,word [r8]
    rol ax,8
    cmp ax,dx
    jne .bad
    test byte [r8+2],0x80               ; a response
    jz .bad
    cmp word [r8+4],0x0100              ; to one question
    jne .bad
    movzx eax,byte [r8+3]
    and eax,15                          ; RCODE
    cmp eax,3
    je .nx
    test eax,eax
    jnz .server
    movzx r10d,word [r8+6]
    rol r10w,8                          ; answer records
    mov ecx,12
    call dns_skip_name
    test eax,eax
    jz .bad
    add ecx,4                           ; QTYPE, QCLASS
    cmp ecx,r9d
    ja .bad
.rr:
    test r10d,r10d
    jz .noaddr
    call dns_skip_name
    test eax,eax
    jz .bad
    lea eax,[ecx+10]                    ; TYPE, CLASS, TTL, RDLENGTH
    cmp eax,r9d
    ja .bad
    movzx r11d,word [r8+rcx+8]
    rol r11w,8                          ; RDLENGTH
    lea eax,[ecx+r11d+10]
    cmp eax,r9d
    ja .bad
    cmp dword [r8+rcx],0x01000100       ; A, IN
    jne .next
    cmp r11d,4
    jne .next
    mov edx,[r8+rcx+10]
    mov eax,DNS_OK
    ret
.next:
    lea ecx,[ecx+r11d+10]
    dec r10d
    jmp .rr
.nx:
    mov eax,DNS_E_NXDOMAIN
    ret
.server:
    mov eax,DNS_E_SERVER
    ret
.noaddr:
    mov eax,DNS_E_NOADDR
    ret
.bad:
    mov eax,DNS_E_BAD
    ret

; net_dns_rx: from net_udp_rx, for a datagram from port 53. edi = source IP
; (NBO), rdx = UDP header, eax = UDP length, r9d = destination port. Only the
; server that was asked, answering to the port and id of the query in flight,
; is listened to.
net_dns_rx:
    cmp byte [dns_state],DNS_WAITING
    jne .ret
    cmp edi,[dns_server]
    jne .ret
    cmp r9w,[dns_port]
    jne .ret
    lea rdi,[rdx+8]
    lea esi,[eax-8]
    movzx edx,word [dns_id]
    call dns_parse_reply
    cmp eax,DNS_E_BAD
    je .ret                             ; keep waiting for the real one
    mov [dns_result],al
    mov [dns_ip],edx
    mov byte [dns_state],DNS_DONE
.ret:
    ret

dns_resolve:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13d,esi
    call net_parse_ipv4
    test eax,eax
    mov eax,DNS_OK
    jnz .ret
    mov eax,DNS_E_DOWN
    cmp byte [net_up],0
    je .ret
    rdtsc
    mov ebx,eax
    imul eax,eax,0x9e3779b1
    shr eax,16
    mov [dns_id],ax
    and ebx,0x3fff
    add ebx,49152
    mov [dns_port],bx
    mov rdi,r12
    mov esi,r13d
    lea rdx,[dns_buf]
    movzx ecx,word [dns_id]
    call dns_build_query
    mov r14d,eax                        ; query length
    test eax,eax
    mov eax,DNS_E_NAME
    jz .ret
    mov eax,[net_dns]
    test eax,eax
    jnz .server
    mov eax,[net_gw]
    test eax,eax
    jnz .server
    mov eax,DNS_E_NOSERVER
    jmp .ret
.server:
    mov [dns_server],eax
    xor ebx,ebx                         ; tries
.try:
    mov byte [dns_state],DNS_WAITING
    mov edi,[dns_server]
    movzx esi,word [dns_port]
    mov edx,DNS_PORT
    lea rcx,[dns_buf]
    mov r8d,r14d
    xor r9d,r9d
    call net_udp_send
    call net_now_ms
    lea r15,[rax+DNS_TRY_MS]
.wait:
    call net_poll_rx_only
    cmp byte [dns_state],DNS_DONE
    je .done
    call net_now_ms
    cmp rax,r15
    jae .next
    pause
    jmp .wait
.next:
    inc ebx
    cmp ebx,DNS_TRIES
    jb .try
    mov byte [dns_state],DNS_IDLE
    mov eax,DNS_E_TIMEOUT
    jmp .ret
.done:
    mov byte [dns_state],DNS_IDLE
    movzx eax,byte [dns_result]
    mov edx,[dns_ip]
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
