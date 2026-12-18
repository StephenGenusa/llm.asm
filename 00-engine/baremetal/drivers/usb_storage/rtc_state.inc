; drivers/usb_storage/rtc_state.inc - UEFI RTC wall-clock state for FAT timestamps
rtc_efi_time:       resb 16             ; EFI_TIME snapshot captured before ExitBootServices
rtc_boot_sec:       resq 1              ; seconds since 1980-01-01 00:00:00 at boot
rtc_boot_tsc:       resq 1              ; RDTSC captured right alongside EFI GetTime
rtc_valid:          resb 1              ; 1 = rtc_boot_sec is valid, 0 = fallback (2026-01-01)
resb 7
