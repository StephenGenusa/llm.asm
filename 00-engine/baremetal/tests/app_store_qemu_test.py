#!/usr/bin/env python3
"""QEMU proof that apps survive a reboot (os/app_store.inc, the app_save and app_load tools).

    app_store_qemu_test.py IMAGE EFI [WORKDIR]

IMAGE  a USB disk image from `make usb-img` (it is copied; the copy is written to)
EFI    BOOTX64_QWEN35.EFI built with -DUSB_MSC_SELFTEST (make app-save-test builds it)

Boots the copy three times on q35 + OVMF + qemu-xhci with no GPU and runs the shell command
`apptest`, which starts the app registry as the agent screen does and calls the agent's tools,
printing what the model would be told. First boot: the app is written, compiled and saved.
fsck.fat and mtools then read the file from the image. Second boot: the app is there before
anything is asked, and app_load undoes a change made in RAM. Then the file is edited from here,
as on another computer, and the third boot runs the edited source.
"""
import datetime, hashlib, json, os, shutil, socket, subprocess, sys, time

img, efi = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
work = os.path.abspath(sys.argv[3] if len(sys.argv) > 3 else "build/usbmsc/qemu_apps")
OVMF_CODE = os.environ.get("OVMF_CODE", "/usr/share/OVMF/OVMF_CODE_4M.fd")
OVMF_VARS = os.environ.get("OVMF_VARS", "/usr/share/OVMF/OVMF_VARS_4M.fd")
NAME = "Self Test"
V1 = "#include <os.h>\nint n = 1;\nvoid on_draw() { clear(0x102030); num(8, 8, n, 0xffffff); }\n"
V2 = V1.replace("n = 1", "n = 2").replace("0x102030", "0x302010")
V3 = V1.replace("n = 1", "n = 3")

def fnv16(name):
    h = 0x811C9DC5
    for b in name.encode(): h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return (h ^ h >> 16) & 0xFFFF
FILE = f"SELF{fnv16(NAME):04X}.C"

shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
disk = work + "/disk.img"
subprocess.run(["cp", "--sparse=always", img, disk], check=True)
def gpt_part(want_name):
    with open(disk, "rb") as f:
        f.seek(512); hdr = f.read(512)
        if hdr[:8] != b"EFI PART": return None
        ent_lba = int.from_bytes(hdr[72:80], "little")
        ent_cnt = min(int.from_bytes(hdr[80:84], "little"), 128)
        ent_sz = int.from_bytes(hdr[84:88], "little")
        f.seek(ent_lba * 512); raw = f.read(ent_cnt * ent_sz)
    for i in range(ent_cnt):
        e = raw[i * ent_sz:(i + 1) * ent_sz]
        if e[:16] == bytes(16): continue
        name = e[56:128].decode("utf-16le", errors="ignore").split("\x00", 1)[0]
        if name == want_name:
            first = int.from_bytes(e[32:40], "little")
            last = int.from_bytes(e[40:48], "little")
            return first, last - first + 1
    return None

ESP_LOC = gpt_part("LLM_ASM_ESP") or (2048, 100 * 2048)
DATA_LOC = gpt_part("LLM_ASM_DATA")
TARGET_LOC = DATA_LOC or ESP_LOC
ESP_PART = f"{disk}@@{ESP_LOC[0] * 512}"
PART = f"{disk}@@{TARGET_LOC[0] * 512}"
def tool(*cmd, data=None):
    p = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, MTOOLS_SKIP_CHECK="1"))
    return p.returncode, p.stdout
assert tool("mcopy", "-o", "-i", ESP_PART, efi, "::/EFI/BOOT/BOOTX64.EFI")[0] == 0
def read_loc(loc):
    with open(disk, "rb") as f:
        f.seek(loc[0] * 512); return f.read(loc[1] * 512)
esp_sha_before = hashlib.sha256(read_loc(ESP_LOC)).hexdigest()

def boot(name, cmd="apptest"):
    """Boot, run one shell command; -> the serial text and the tools' answers."""
    out = f"{work}/{name}"; os.makedirs(out); shutil.copy(OVMF_VARS, out + "/vars.fd")
    q = subprocess.Popen(["qemu-system-x86_64", "-machine", "q35,accel=kvm", "-cpu", "host", "-m", "4G", "-smp", "2",
        "-display", "none", "-vga", "std", "-no-reboot",
        "-chardev", f"socket,id=ser0,path={out}/serial.sock,server=on,wait=off,logfile={out}/serial.log", "-serial", "chardev:ser0",
        "-monitor", f"unix:{out}/mon.sock,server,nowait",
        "-drive", f"if=pflash,unit=0,format=raw,readonly=on,file={OVMF_CODE}",
        "-drive", f"if=pflash,unit=1,format=raw,file={out}/vars.fd",
        "-drive", f"if=none,id=stick,format=raw,file={disk}",
        "-netdev", "user,id=n0", "-device", "e1000,netdev=n0",
        "-device", "qemu-xhci,id=xhci", "-device", "usb-kbd,bus=xhci.0", "-device", "usb-storage,bus=xhci.0,drive=stick,bootindex=1"],
        stdout=subprocess.DEVNULL, stderr=open(out + "/qemu.err", "w"))
    def conn(p):
        for _ in range(100):
            try:
                s = socket.socket(socket.AF_UNIX); s.connect(p); s.settimeout(0.2); return s
            except OSError: time.sleep(0.2)
        raise SystemExit(f"{name}: QEMU did not start: " + open(out + "/qemu.err").read())
    try:
        ser, mon = conn(out + "/serial.sock"), conn(out + "/mon.sock"); log = b""
        def pump(sec, prompts=0):                       # always read: an unread socket stalls the guest
            nonlocal log
            t = time.time()
            while time.time() - t < sec:
                try: log += ser.recv(65536)
                except socket.timeout: pass
                if prompts and log.count(b"m0> ") >= prompts: return True
            return False
        if not pump(240, 1): raise SystemExit(f"{name}: no shell prompt (see {out}/serial.log)")
        for ch in cmd + "\r":
            ser.send(ch.encode()); pump(0.05)
        if not pump(60, 2): raise SystemExit(f"{name}: {cmd} did not return (see {out}/serial.log)")
        mon.sendall(b"quit\n"); q.wait(timeout=10)
    finally:
        if q.poll() is None: q.kill()
    text = log.decode(errors="replace").replace("\r", "")
    text = text[text.index(cmd):]
    return text, [json.loads(l) for l in text.split("\n") if l.startswith("{")]

def check(what, cond, text):
    if not cond: raise SystemExit(f"FAIL {what}\n{text[-2500:]}")
def names(listing): return {a["name"]: (a["lang"], a["status"]) for a in listing["apps"]}
def saved(listing): return {a["name"]: a["saved"] for a in listing["apps"]}
def on_drive():
    rc, out = tool("mdir", "-b", "-i", PART, "::/LLMASM")
    return sorted(out.decode().split()) if rc == 0 else None

check("before: nothing is saved on the image", on_drive() is None, "")
t, r = boot("1-save")
check("first boot: only the built-in app, and no docs", len(r) == 4 and names(r[0]) == {"sysmon": ("c", "ready")} and r[0]["docs"] == [], t)
check("first boot: the app compiles", r[1].get("ok") is True and r[1]["name"] == NAME, t)
check("first boot: app_save names the file", r[2] == {"ok": True, "name": NAME, "file": "/LLMASM/" + FILE}, t)
check("first boot: saving all saves it, and not the built-in app", r[3] == {"ok": True, "saved": 1, "docs": 0, "not_saved": 0}, t)
check("first boot: done", "APPTEST SAVED" in t, t)
open(work + "/target.img", "wb").write(read_loc(TARGET_LOC))
rc, out = tool("fsck.fat", "-n", work + "/target.img")
check("the file system is clean", rc == 0, out.decode())
check("one file, in /LLMASM", on_drive() == ["::/LLMASM/" + FILE], str(on_drive()))
check("it is the source under its name", tool("mcopy", "-i", PART, "::/LLMASM/" + FILE, "-") == (0, f"// llm.asm app: {NAME}\n{V1}".encode()), t)
rc_d, mdir_out = tool("mdir", "-i", PART, "::/LLMASM")
mdir_txt = mdir_out.decode(errors="replace")
now_utc = datetime.datetime.now(datetime.timezone.utc)
valid_dates = {(now_utc + datetime.timedelta(days=d)).strftime("%Y-%m-%d") for d in (-1, 0, 1)}
file_line = next((l for l in mdir_txt.splitlines() if FILE[:8] in l), "")
check("saved file carries real UEFI RTC date", rc_d == 0 and any(d in file_line for d in valid_dates) and (now_utc.strftime("%Y-%m-%d") == "2026-01-01" or "2026-01-01  0:00" not in file_line), f"valid={sorted(valid_dates)} line={file_line!r}\n{mdir_txt}")
if DATA_LOC:
    check("LLM_ASM_ESP untouched byte-for-byte", hashlib.sha256(read_loc(ESP_LOC)).hexdigest() == esp_sha_before, "")
else:
    check("the loader is as it was", tool("mcopy", "-i", ESP_PART, "::/EFI/BOOT/BOOTX64.EFI", "-") == (0, open(efi, "rb").read()), t)

t, r = boot("2-load")
check("second boot: the app is there when the registry starts", len(r) == 5 and names(r[0]) == {"sysmon": ("c", "ready"), NAME: ("c", "ready")}, t)
check("second boot: and listed as saved, the built-in one as not", saved(r[0]) == {"sysmon": "no", NAME: "yes"}, t)
check("second boot: with its source", r[1] == {"ok": True, "name": NAME, "lang": "c", "code": V1}, t)
check("second boot: changed in RAM", r[2].get("ok") is True, t)
check("second boot: app_load", r[3] == {"ok": True, "name": NAME}, t)
check("second boot: brings the saved source back", r[4]["code"] == V1, t)
check("second boot: done", "APPTEST LOADED" in t, t)

open(work + "/edit.c", "w").write(f"// llm.asm app: {NAME}\n{V3}")      # edited on another computer
assert tool("mcopy", "-o", "-i", PART, work + "/edit.c", "::/LLMASM/" + FILE)[0] == 0
open(work + "/hand.c", "w").write(V2)                                   # and one written there
assert tool("mcopy", "-i", PART, work + "/hand.c", "::/LLMASM/HAND.C")[0] == 0
t, r = boot("3-edited")
check("third boot: both are apps", names(r[0]) == {"sysmon": ("c", "ready"), NAME: ("c", "ready"), "hand": ("c", "ready")}, t)
check("third boot: the edited source runs", r[1]["code"] == V3, t)
open(work + "/target.img", "wb").write(read_loc(TARGET_LOC))
rc, out = tool("fsck.fat", "-n", work + "/target.img")
check("the file system is still clean", rc == 0, out.decode())
if DATA_LOC:
    check("LLM_ASM_ESP still untouched after all 3 boots", hashlib.sha256(read_loc(ESP_LOC)).hexdigest() == esp_sha_before, "")
# The model's notes (os/doc_fs.inc), through its tools, and on the drive with the apps.
DOC1 = '# Self Test\n\nShows n. Next: "v3" counts clicks.\n'
DOCFILE = FILE[:-1] + "MD"
t, r = boot("4-docs", "doctest")
check("docs: none before one is written", len(r) == 8 and r[0] == {"ok": False, "error": "Doc not found"}, t)
check("docs: doc_write", r[1] == {"ok": True, "name": NAME, "bytes": len(DOC1)}, t)
check("docs: doc_read gives the text back", r[2] == {"ok": True, "name": NAME, "text": DOC1}, t)
check("docs: app_list names it, not saved yet; the app is", r[3]["docs"] == [{"name": NAME, "saved": "no"}] and saved(r[3])[NAME] == "yes" and r[3]["not_loaded"] == [], t)
check("docs: a write without text is refused", r[4] == {"ok": False, "error": "the text is empty"}, t)
check("docs: and leaves the doc", r[5] == r[2], t)
check("docs: app_save saves the app and the doc of its name", r[6] == {"ok": True, "name": NAME, "file": "/LLMASM/" + FILE, "doc": "/LLMASM/" + DOCFILE}, t)
check("docs: saving all counts them apart", r[7] == {"ok": True, "saved": 2, "docs": 1, "not_saved": 0}, t)
check("docs: done", "DOCTEST SAVED" in t, t)
check("docs: the Markdown file is beside the source", on_drive() == sorted("::/LLMASM/" + f for f in (FILE, DOCFILE, "HAND.C")), str(on_drive()))
check("docs: it is the text under its name", tool("mcopy", "-i", PART, "::/LLMASM/" + DOCFILE, "-") == (0, f"<!-- llm.asm doc: {NAME} -->\n{DOC1}".encode()), t)
open(work + "/notes.md", "w").write("# By hand\n")                      # and one written on another computer
assert tool("mcopy", "-i", PART, work + "/notes.md", "::/LLMASM/NOTES.MD")[0] == 0
on_drive_before_delete = on_drive()
t, r = boot("5-docs-again", "doctest")
check("docs, next boot: the doc is there before anything is asked", len(r) == 16 and r[0] == {"ok": True, "name": NAME, "text": DOC1}, t)
check("docs, next boot: changed in RAM", r[1] == {"ok": True, "name": NAME, "bytes": 14}, t)
check("docs, next boot: app_list says it has changed since it was saved", {"name": NAME, "saved": "changed"} in r[2]["docs"] and saved(r[2])[NAME] == "yes", t)
check("unload: refused while the doc is not saved as it is", r[3].get("ok") is False and "save it first" in r[3]["error"], t)
check("docs, next boot: app_load brings the app and its doc back", r[4] == {"ok": True, "name": NAME, "doc": True}, t)
check("docs, next boot: as saved", r[5] == r[0], t)
check("docs, next boot: both docs are saved, the one written elsewhere too", sorted(d["name"] + ":" + d["saved"] for d in r[6]["docs"]) == [NAME + ":yes", "notes:yes"] and r[6]["not_loaded"] == [], t)
check("unload: the app and its doc leave RAM", r[7] == {"ok": True, "name": NAME, "app": True, "doc": True}, t)
check("unload: and are listed as on the drive, not loaded", NAME not in names(r[8]) and r[8]["docs"] == [{"name": "notes", "saved": "yes"}]
      and sorted((x["name"], x["kind"]) for x in r[8]["not_loaded"]) == [(NAME, "c"), (NAME, "doc")], t)
check("unload: the files are still there", "::/LLMASM/" + FILE in on_drive_before_delete and "::/LLMASM/" + DOCFILE in on_drive_before_delete, str(on_drive_before_delete))
check("unload: app_load brings both back", r[9] == {"ok": True, "name": NAME, "doc": True}, t)
check("rename: the app and its doc", r[10] == {"ok": True, "name": "renamed", "app": True, "doc": True}, t)
check("rename: listed under the new name, saved", saved(r[11]).get("renamed") == "yes" and NAME not in names(r[11])
      and sorted(d["name"] + ":" + d["saved"] for d in r[11]["docs"]) == ["notes:yes", "renamed:yes"] and r[11]["not_loaded"] == [], t)
check("rename: and back", r[12] == {"ok": True, "name": NAME, "app": True, "doc": True}, t)
check("delete: the app, its doc and both files", r[13] == {"ok": True, "name": NAME, "app": True, "doc": True, "files": 2}, t)
check("delete: neither is listed any more", NAME not in names(r[14]) and r[14]["docs"] == [{"name": "notes", "saved": "yes"}] and saved(r[14])["hand"] == "yes" and saved(r[14])["sysmon"] == "no" and r[14]["not_loaded"] == [], t)
check("delete: asked again, nothing has that name", r[15] == {"ok": False, "error": "nothing has that name: no app, no doc, no saved file"}, t)
check("delete: the two files are off the drive, the others stay (none under the name it had for a while)", on_drive() == ["::/LLMASM/HAND.C", "::/LLMASM/NOTES.MD"], str(on_drive()))
check("docs, next boot: done", "DOCTEST LOADED" in t, t)
open(work + "/target.img", "wb").write(read_loc(TARGET_LOC))
rc, out = tool("fsck.fat", "-n", work + "/target.img")
check("docs: the file system is clean", rc == 0, out.decode())
if DATA_LOC:
    check("docs: LLM_ASM_ESP untouched", hashlib.sha256(read_loc(ESP_LOC)).hexdigest() == esp_sha_before, "")
print("ok docs: written, read back, listed, saved as", "/LLMASM/" + DOCFILE + ",", "loaded at the next boot, written elsewhere")
print("ok saved apps: written and saved, loaded at the next boot, app_load, edited elsewhere;", "/LLMASM/" + FILE)
