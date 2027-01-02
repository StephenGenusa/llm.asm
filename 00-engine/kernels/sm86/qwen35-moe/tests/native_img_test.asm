; tests/native_img_test.asm - host_img.inc compiled as a Linux shared library
; for strict TDD verification of BMP/PPM/PNG decoding, bilinear resize, and patch extraction.
default rel
bits 64

section .text
global t_img_set_scratch, t_img_decode, t_img_resize_bilinear, t_img_extract_patches

%include "host_img.inc"

t_img_set_scratch:
    jmp img_set_scratch

t_img_decode:
    jmp img_decode

t_img_resize_bilinear:
    jmp img_resize_bilinear

t_img_extract_patches:
    jmp img_extract_patches
