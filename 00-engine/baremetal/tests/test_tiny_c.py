#!/usr/bin/env python3
"""Offline test suite for Pure-NASM Standard-C compiler & safe VM (os/tiny_c.inc)."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BIN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/test_tiny_c")


def run_c(code: str, keys: str = "", ticks: int = 0, libs: dict = None, tool_args: list = None, tool_cap: int = None):
    tmp_paths = []
    cmd = [str(BIN)]
    if libs:
        for name, src in libs.items():
            with tempfile.NamedTemporaryFile("w", suffix=".h", delete=False) as lfp:
                lfp.write(src)
                lpath = lfp.name
            tmp_paths.append(lpath)
            cmd.extend(["-L", name, lpath])
    if tool_cap is not None:
        cmd.extend(["-C", str(tool_cap)])
    if tool_args:
        for a in tool_args:
            cmd.extend(["-T", a])
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as fp:
        fp.write(code)
        path = fp.name
    tmp_paths.append(path)
    try:
        cmd.append(path)
        if keys or ticks:
            cmd.append(keys)
        if ticks:
            cmd.append(str(ticks))
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        return p.returncode, p.stdout, p.stderr
    finally:
        for tp in tmp_paths:
            if os.path.exists(tp):
                os.unlink(tp)


def selftest_ret(out: str) -> int:
    for ln in out.splitlines():
        if ln.startswith("SELFTEST_RET="):
            return int(ln.split("=", 1)[1])
    raise AssertionError(f"No SELFTEST_RET in output:\n{out}")


def main_ret(out: str) -> int:
    for ln in out.splitlines():
        if ln.startswith("MAIN_RET="):
            return int(ln.split("=", 1)[1])
    raise AssertionError(f"No MAIN_RET in output:\n{out}")


def test_arithmetic_and_precedence():
    code = r"""
    #include <os.h>
    #define BASE 10
    #define MASK (0xFF & 0x0F)
    // Line comment test
    /* Block
       comment test */
    int main() {
        int a = 2 + 3 * 4;           // 14
        int b = (2 + 3) * 4;         // 20
        int c = 100 / 7;             // 14
        int d = 100 % 7;             // 2
        int e = (1 << 4) | (MASK ^ 5); // 16 | 10 = 26
        int f = (a > 10) ? 7 : 99;   // 7
        int g = ~0;                  // -1
        int h = BASE;                // 10
        h += 5;                      // 15
        h -= 3;                      // 12
        h *= 2;                      // 24
        h /= 4;                      // 6
        h %= 4;                      // 2
        int pre = ++h;               // h=3, pre=3
        int post = h++;              // post=3, h=4
        // Short-circuit test: RHS must NOT execute!
        int side = 0;
        int sc1 = (0 && (++side));
        int sc2 = (1 || (++side));
        return a + b + c + d + e + f + g + pre + post + h + side * 1000 + sc1 + sc2;
        // 14 + 20 + 14 + 2 + 26 + 7 - 1 + 3 + 3 + 4 + 0 + 0 + 1 = 93
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert main_ret(out) == 93, f"got {main_ret(out)}, expected 93\n{out}"
    print("PASS arithmetic, precedence, #define, bitwise, ternary, ++/--, short-circuit")


def test_constant_operator_precedence():
    cases = (
        ("1 | 2 & 4", 1),
        ("1 | 3 ^ 1", 3),
        ("7 ^ 3 & 1", 6),
        ("12 & 1 << 2", 4),
        ("1 | 8 >> 2", 3),
        ("1 ^ 1 << 2", 5),
        ("2 << 1 + 1", 8),
        ("(~0 & 15) ^ (2 + 3 * 4)", 1),
        ("(1 | 2) & 4", 0),
        ("64 >> 2 << 1", 32),
        ("1 | 2 | 4 ^ 3 ^ 1 & 7 & 3", 7),
    )
    for expr, expected in cases:
        code = f"""
        int value = {expr};
        int main() {{ return value != {expected} || value != ({expr}); }}
        """
        rc, out, err = run_c(code)
        assert rc == 0 and main_ret(out) == 0, (expr, expected, rc, out, err)

    code = """
    int values[8 | 7 & 3] = {1 | 2 & 4, 12 & 1 << 2};
    int main() {
        char local[8 | 7 & 3];
        if (sizeof(values) != 44 || sizeof(local) != 11) return 1;
        if (values[0] != 1 || values[1] != 4) return 2;
        switch (11) {
        case 8 | 7 & 3: return 0;
        default: return 3;
        }
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 0, (rc, out, err)
    print("PASS constant operator precedence (initializers, array bounds, switch labels)")


def test_sizeof_string_literals():
    cases = (
        ('""', 1),
        ('"a"', 2),
        ('"hello"', 6),
        (r'"a\0b"', 4),
        (r'"\0"', 2),
        (r'"a\n\tb"', 5),
        ('"ab" "cd"', 5),
        (r'"a\0" "bc"', 5),
        ('"' + 'x' * 300 + '"', 301),
    )
    for literal, expected in cases:
        code = f"""
        char prior[] = "already allocated";
        int main() {{
            int size = sizeof({literal});
            return size != {expected} || sizeof("next") != 5
                || sizeof(prior) != 18;
        }}
        """
        rc, out, err = run_c(code)
        assert rc == 0 and main_ret(out) == 0, (literal, expected, rc, out, err)

    code = """
    int main() {
        char c = 'a';
        char a[7];
        char *p = "hello";
        return sizeof(char) != 1 || sizeof(int) != 4 || sizeof(c) != 1
            || sizeof(a) != 7 || sizeof(p) != sizeof(char *) || sizeof(42) != 4;
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 0, (rc, out, err)
    print("PASS sizeof string literals (10 fixtures, escapes, concatenation, existing operands)")


def test_unsigned_char_casts():
    values = (-257, -256, -255, -1, 0, 1, 127, 128, 255, 256, 257, 300,
              65535, 65536, 2147483647, -2147483648)
    for value in values:
        expected = value % 256
        code = f"""
        int source = {value};
        int narrow(int x) {{ return (unsigned char)x; }}
        int main() {{
            int converted = (unsigned char)source;
            return converted != {expected} || narrow(source) != {expected}
                || (unsigned char)({value}) != {expected}
                || (int)(unsigned char)source != {expected};
        }}
        """
        rc, out, err = run_c(code)
        assert rc == 0 and main_ret(out) == 0, (value, expected, rc, out, err)

    code = """
    int calls = 0;
    int next() { calls++; return 300; }
    int main() {
        int value = 5 + (unsigned char)next() * 2;
        int x = 255;
        int previous = (unsigned char)x++;
        return value != 93 || calls != 1 || previous != 255 || x != 256
            || (unsigned char)(x + 1) != 1;
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 0, (rc, out, err)

    code = """
    char padding[300];
    char bytes[2] = {17, 23};
    int main() {
        unsigned char *p = (unsigned char *)bytes;
        unsigned char **pp = (unsigned char **)&p;
        return p[0] != 17 || p[1] != 23 || (*pp)[1] != 23
            || (char *)p != bytes || (int)300 != 300;
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 0, (rc, out, err)
    print("PASS unsigned char casts (18 fixtures, boundaries, side effects, pointer controls)")


def test_control_flow_and_switch():
    code = r"""
    int main() {
        int sum = 0;
        for (int i = 0; i < 10; i++) {
            if (i == 3) continue;
            if (i == 8) break;
            sum += i; // 0+1+2+4+5+6+7 = 25
        }
        // Re-declare 'int i' in second C99 for-loop (block scoping!)
        for (int i = 1; i <= 4; i++) {
            switch (i) {
                case 1:
                case 2:
                    sum += 10; // fallthrough: +10 for 1, +10 for 2
                    break;
                case 3:
                    sum += 100;
                    break;
                default:
                    sum += 1000;
                    break;
            }
        }
        int w = 0;
        do {
            w++;
        } while (w < 5);
        int k = 4;
        while (k > 0) {
            sum += k;
            k--;
        }
        // 25 + 10 + 10 + 100 + 1000 + 5 + (4+3+2+1=10) = 1160? wait: w not added yet
        return sum + w; // 25 + 1120 + 10 + 5 = 1160
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert main_ret(out) == 1160, f"got {main_ret(out)}\n{out}"
    print("PASS for/while/do-while, block scope, break/continue, switch/case fallthrough")


def test_recursion_and_forward_calls():
    code = r"""
    int main() {
        return fib(10) + is_even(8) * 100 + is_odd(7) * 10;
    }
    int fib(int n) {
        if (n <= 1) return n;
        return fib(n - 1) + fib(n - 2);
    }
    int is_odd(int n);
    int is_even(int n) {
        if (n == 0) return 1;
        return is_odd(n - 1);
    }
    int is_odd(int n) {
        if (n == 0) return 0;
        return is_even(n - 1);
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert main_ret(out) == 165, f"got {main_ret(out)}, expected 165\n{out}"
    print("PASS recursion fib(10)==55, forward prototypes & out-of-order mutual calls")


def test_arrays_pointers_strings():
    code = r"""
    int g_arr[] = {10, 20, 30, 40};
    int g_2d[2][3] = {{1, 2, 3}, {4, 5, 6}};
    int grid[4][4];
    const char *labels[] = {"7", "8", "9", "+"};
    char msg[32] = "hello";

    void inc_ptr(int *p) {
        *p += 5;
    }

    int main() {
        int x = 12;
        inc_ptr(&x);                 // x = 17
        int *p = g_arr;
        int s = p[0] + *(p + 2);     // 10 + 30 = 40
        grid[2][3] = 77;
        int loc2d[2][2] = {{10, 20}, {30, 40}};
        const char *lkeys[] = {"7", "8", "9", "+"};
        char lstr[] = "hi";
        int loc_u2d[][3] = {{1, 2, 3}, {4, 5, 6}};
        char buf[32];
        itoa(-123, buf);
        int l1 = strlen(msg);        // 5
        int l2 = strlen(buf);        // 4 ("-123")
        int c0 = labels[3][0];       // '+' == 43
        int eq = (strcmp(buf, "-123") == 0); // 1
        return x + s + grid[2][3] + l1 + l2 + c0 + eq + g_2d[1][2] + loc2d[1][0]
               + (lkeys[3][0] == '+') + strlen(lstr) + loc_u2d[1][2];
        // 17 + 40 + 77 + 5 + 4 + 43 + 1 + 6 + 30 + 1 + 2 + 6 = 232
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert main_ret(out) == 232, f"got {main_ret(out)}, expected 232\n{out}"
    print("PASS 1D/2D arrays (incl. unsized local [] & nested 2D brace init), pointers, strlen/itoa/strcmp")


def test_global_string_initializers():
    cases = (
        ('"ab"', [97, 98, 0]),
        ('""', [0]),
        ('"abc"', [97, 98, 99, 0]),
        (r'"a\0b"', [97, 0, 98, 0]),
        (r'"\0ab"', [0, 97, 98, 0]),
        ('"a" "bc"', [97, 98, 99, 0]),
        (r'"a\0" "bc"', [97, 0, 98, 99, 0]),
        (r'"a\nb"', [97, 10, 98, 0]),
    )
    for literal, data in cases:
        sizes = [None, len(data), len(data) + 5]
        if len(data) > 1:
            sizes.append(len(data) - 1)  # C permits omitting the final terminator.
        for size in sizes:
            count = len(data) if size is None else size
            expected = (data + [0] * count)[:count]
            checks = " || ".join(f"s[{i}] != {byte}" for i, byte in enumerate(expected))
            code = f"""
            int before = 17;
            char s[{'' if size is None else size}] = {literal};
            char after[] = "ok";
            int main() {{
                return sizeof(s) != {count} || {checks}
                    || before != 17 || sizeof(after) != 3
                    || after[0] != 'o' || after[1] != 'k' || after[2] != 0;
            }}
            """
            rc, out, err = run_c(code)
            assert rc == 0 and main_ret(out) == 0, (literal, size, rc, out, err)

    code = """
    char first[8] = "ab", second[] = "xyz", third[6] = "c";
    int main() {
        first[0] = 'z';
        return sizeof(second) != 4 || first[3] != 0 || first[7] != 0
            || first[0] != 'z' || second[0] != 'x' || second[3] != 0
            || third[0] != 'c' || third[2] != 0 || third[5] != 0;
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 0, (rc, out, err)
    print("PASS global string initializers (32 layouts, size, padding, embedded NULs)")


def test_partial_local_initializers():
    cases = [
        ("int a[3] = {1}", "a[2]", 0),
        ("unsigned char a[5] = {7}", "a[4] + a[0]", 7),
        ('char a[5] = "hi"', "a[4] + a[2] + a[0]", 104),
        ("int *a[3] = {0}", "a[2] == 0", 1),
        ("int a[1024] = {9}", "a[1023] + a[0]", 9),
    ]
    for declaration, expression, expected in cases:
        # A previous call dirties the entire area used by the next frame.
        code = f"""
        int dirty() {{ char bytes[4096]; memset(bytes, 85, 4096); return 0; }}
        int read() {{ {declaration}; return {expression}; }}
        int main() {{ dirty(); return read(); }}
        """
        rc, out, err = run_c(code)
        assert rc == 0 and main_ret(out) == expected, (declaration, rc, out, err)

    # Explicit expressions run once, and each loop execution resets the tail.
    code = """
    int main() {
        int count = 0;
        int sum = 0;
        for (int i = 0; i < 3; i++) {
            int a[3] = {++count};
            sum += a[0] + a[2];
            a[2] = 100;
        }
        return sum * 10 + count;
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 63, (rc, out, err)

    # The VM starts a fresh execution for every callback, reusing local data.
    code = """
    int total = 0;
    void on_tick() {
        int a[3] = {1};
        total += a[0] + a[2];
        a[2] = 100;
    }
    void on_draw() { num(10, 10, total, 0x4ade80); }
    """
    rc, out, err = run_c(code, ticks=3)
    assert rc == 0 and "DRAW num(10,10,3,0x4ade80)" in out, (rc, out, err)
    print("PASS omitted local elements (int/byte/pointer/string, large array, loop, callbacks)")


def test_local_string_embedded_nuls():
    cases = (
        (r'"a\0b"', [97, 0, 98, 0]),
        (r'"\0ab"', [0, 97, 98, 0]),
        (r'"a\0\0b"', [97, 0, 0, 98, 0]),
        (r'"ab\0"', [97, 98, 0, 0]),
        ('""', [0]),
        ('"ab"', [97, 98, 0]),
    )
    for literal, data in cases:
        sizes = [None, len(data), len(data) + 5]
        if len(data) > 1:
            sizes.append(len(data) - 1)
        for size in sizes:
            count = len(data) if size is None else size
            expected = (data + [0] * count)[:count]
            checks = " || ".join(f"s[{i}] != {byte}" for i, byte in enumerate(expected))
            code = f"""
            int main() {{
                for (int pass = 0; pass < 3; pass++) {{
                    char s[{'' if size is None else size}] = {literal};
                    if (sizeof(s) != {count} || {checks}) return 1;
                    for (int i = 0; i < {count}; i++) s[i] = 85;
                }}
                return 0;
            }}
            """
            rc, out, err = run_c(code)
            assert rc == 0 and main_ret(out) == 0, (literal, size, rc, out, err)

    code = r"""
    int main() {
        char a[8] = "a\0" "bc", b[4] = "x\0y";
        return a[0] != 'a' || a[1] != 0 || a[2] != 'b' || a[3] != 'c'
            || a[4] != 0 || a[7] != 0 || b[0] != 'x' || b[1] != 0
            || b[2] != 'y' || b[3] != 0;
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 0, (rc, out, err)
    print("PASS local string embedded NULs (24 layouts, repeated initialization, padding)")


def test_nested_initializer_rows():
    cases = [
        ("{{1}, {2}}", [1, 0, 0, 2, 0, 0]),
        ("{{1, 2}, {3, 4}}", [1, 2, 0, 3, 4, 0]),
        ("{{1, 2, 3}, {4, 5, 6}}", [1, 2, 3, 4, 5, 6]),
        ("{{}, {2}, {}}", [0, 0, 0, 2, 0, 0, 0, 0, 0]),
        ("{{1,}, {2,},}", [1, 0, 0, 2, 0, 0]),
        ("{1, 2, 3, 4}", [1, 2, 3, 4, 0, 0]),
        ("{{1}, 2, 3, 4, {5}}", [1, 0, 0, 2, 3, 4, 5, 0, 0]),
        ("{1, {2}, 3, {4}}", [1, 2, 3, 4, 0, 0]),
        ("{{/* row */ (1 + 2)}, /* next */ {4}}", [3, 0, 0, 4, 0, 0]),
    ]
    for init, expected in cases:
        for ctype, width in (("int", 4), ("unsigned char", 1)):
            for inferred in (False, True):
                rows = "" if inferred else str(len(expected) // 3)
                declaration = f"{ctype} a[{rows}][3] = {init};"
                checks = [f"a[{i // 3}][{i % 3}] != {value}"
                          for i, value in enumerate(expected)]
                checks.append(f"sizeof(a) != {len(expected) * width}")
                result = " || ".join(checks)
                for local in (False, True):
                    code = f"""
                    {'' if local else declaration}
                    int dirty() {{ char data[256]; memset(data, 85, 256); return 0; }}
                    int check() {{ {declaration if local else ''} return {result}; }}
                    int main() {{ dirty(); return check(); }}
                    """
                    rc, out, err = run_c(code)
                    assert rc == 0 and main_ret(out) == 0, (declaration, local, rc, out, err)

    code = """
    int total = 0;
    int calls = 0;
    void on_tick() {
        int a[][3] = {{++calls}, {++calls}};
        total += a[0][0] + a[1][0] + a[0][2] + a[1][2];
        a[0][2] = 100;
        a[1][2] = 100;
    }
    void on_draw() { num(10, 10, total, 0x4ade80); }
    """
    rc, out, err = run_c(code, ticks=3)
    assert rc == 0 and "DRAW num(10,10,21,0x4ade80)" in out, (rc, out, err)

    # Too many values in an inner brace must not spill into the next row.
    for local in (False, True):
        decl = "int a[2][3] = {{1,2,3,4}, {5}};"
        code = f"{'' if local else decl} int main() {{ {decl if local else ''} return 0; }}"
        rc, out, err = run_c(code)
        assert rc == 2 and "COMPILE_ERR" in out, (local, rc, out, err)
    print("PASS nested initializer rows (72 layouts, callback reuse, excess row diagnostics)")


def test_sparse_global_initializer_rows():
    # Padding must not consume the 256 slots reserved for explicit values.
    for cols in (255, 256, 257):
        for ctype, width in (("int", 4), ("unsigned char", 1)):
            for inferred in (False, True):
                for values in ((1, 2), (0, 2), (1, 0, 3)):
                    rows = "" if inferred else str(len(values))
                    init = ", ".join("{" + str(v) + "}" if v else "{}" for v in values)
                    first = " || ".join(f"a[{i}][0] != {v}" for i, v in enumerate(values))
                    code = f"""
                    {ctype} a[{rows}][{cols}] = {{{init}}};
                    int main() {{
                        if ({first} || sizeof(a) != {len(values) * cols * width}) return 1;
                        for (int i = 0; i < {len(values)}; i++)
                            for (int j = 1; j < {cols}; j++)
                                if (a[i][j] != 0) return 2;
                        return 0;
                    }}
                    """
                    rc, out, err = run_c(code)
                    assert rc == 0 and main_ret(out) == 0, (ctype, rows, cols, values, rc, out, err)

    init = ", ".join("{" + str(i + 1) + "}" for i in range(256))
    code = f"""
    int a[][2] = {{{init}}};
    int main() {{
        if (sizeof(a) != 2048) return 1;
        for (int i = 0; i < 256; i++)
            if (a[i][0] != i + 1 || a[i][1] != 0) return 2;
        return 0;
    }}
    """
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 0, (rc, out, err)

    # String allocations must remain separate from the array's destination.
    for rows in ("2", ""):
        code = f"""
        char *a[{rows}][256] = {{{{"ab"}}, {{"cd"}}}};
        int main() {{
            if (a[0][0][0] != 'a' || a[0][0][1] != 'b' || a[0][0][2] != 0) return 1;
            if (a[1][0][0] != 'c' || a[1][0][1] != 'd' || a[1][0][2] != 0) return 2;
            for (int i = 0; i < 2; i++)
                for (int j = 1; j < 256; j++)
                    if (a[i][j] != 0) return 3;
            return 0;
        }}
        """
        rc, out, err = run_c(code)
        assert rc == 0 and main_ret(out) == 0, (rows, rc, out, err)
    print("PASS sparse global rows (39 layouts, slot 255 boundary, 256 values, strings)")


def test_global_initializer_capacity():
    # The static region is 24 KiB, with the first 16 bytes reserved.
    capacity = 24576 - 16
    rejected = []
    for ctype, width in (("int", 4), ("unsigned char", 1)):
        cols = capacity // (2 * width)
        for rows, init in (("2", " = {{1}, {2}}"), ("", " = {{1}, {2}}"), ("2", "")):
            code = f"""
            {ctype} a[{rows}][{cols}]{init};
            int main() {{
                return sizeof(a) != {capacity}
                    || a[0][0] != {1 if init else 0} || a[1][0] != {2 if init else 0}
                    || a[0][{cols - 1}] != 0 || a[1][{cols - 1}] != 0;
            }}
            """
            rc, out, err = run_c(code)
            assert rc == 0 and main_ret(out) == 0, (ctype, rows, init, rc, out, err)
            rejected.append(f"{ctype} a[{rows}][{cols + 1}]{init};")

    rejected += [
        "int a[24577] = {1};",
        "int a[2][24577] = {{1}, {2}};",
        "unsigned char a[128][256] = {{1}, {2}};",
        "unsigned char a[][12288] = {{}, {}, {}};",
        # Earlier globals and string literals also consume the static region.
        "int prefix = 7; int a[2][3070] = {{1}, {2}};",
        'char *a[2][3070] = {{"a"}, {"b"}};',
    ]
    for declaration in rejected:
        rc, out, err = run_c(declaration + " int main() { return 0; }")
        assert rc == 2 and "Static data buffer full" in out, (declaration, rc, out, err)
    print("PASS global initializer capacity (6 valid boundary layouts, 12 rejections)")


def test_interactive_calculator():
    code = r"""
    #include <os.h>

    int acc = 0;
    int cur = 0;
    int op = 0;
    int fresh = 1;
    char disp[32];
    const char *keys[16] = {
        "7", "8", "9", "/",
        "4", "5", "6", "*",
        "1", "2", "3", "-",
        "c", "0", "=", "+"
    };

    void on_init() {
        acc = 0;
        cur = 0;
        op = 0;
        fresh = 1;
    }

    void apply_op() {
        if (op == '+') acc = acc + cur;
        else if (op == '-') acc = acc - cur;
        else if (op == '*') acc = acc * cur;
        else if (op == '/') acc = (cur != 0) ? (acc / cur) : 0;
        else acc = cur;
    }

    void on_key(int k) {
        if (k >= '0' && k <= '9') {
            if (fresh) { cur = 0; fresh = 0; }
            cur = cur * 10 + (k - '0');
        } else if (k == '+' || k == '-' || k == '*' || k == '/') {
            if (!fresh) { apply_op(); cur = acc; }
            else if (op == 0) { acc = cur; }
            op = k;
            fresh = 1;
        } else if (k == '=' || k == 13) {
            apply_op();
            cur = acc;
            op = 0;
            fresh = 1;
        } else if (k == 'c' || k == 'C') {
            on_init();
        } else if (k == 's') {
            cur = cur * cur;
            acc = cur;
        }
    }

    void on_draw() {
        clear(0x0d1117);
        box(16, 16, 432, 40, 0x162235, 0x38bdf8);
        text2(28, 28, "CALC", 0x38bdf8);
        box(16, 72, 432, 64, 0x090d14, 0x243247);
        itoa(cur, disp);
        text2(32, 92, disp, 0x4ade80);
        for (int i = 0; i < 16; i++) {
            int r = i / 4;
            int c = i % 4;
            int bx = 16 + c * 110;
            int by = 156 + r * 96;
            box(bx, by, 100, 84, 0x131b29, 0x243247);
            text2(bx + 42, by + 34, keys[i], 0xe6edf3);
        }
    }
    """
    rc, out, err = run_c(code, keys="1,2,+,5,=")
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert 'DRAW text2(32,92,"17",0x4ade80)' in out, f"Expected 17 on display!\n{out}"

    rc2, out2, err2 = run_c(code, keys="4,2,+,8,=,s")
    assert rc2 == 0, f"rc={rc2}\n{out2}\n{err2}"
    assert 'DRAW text2(32,92,"2500",0x4ade80)' in out2, f"Expected 2500 on display!\n{out2}"
    print("PASS Full Interactive C Calculator (12+5=17, 42+8=50, s->2500 + keypad render)")


def test_snake_game():
    code = r"""
    #include <os.h>
    #define KEY_UP    0x81
    #define KEY_DOWN  0x82
    #define KEY_LEFT  0x83
    #define KEY_RIGHT 0x84

    int sx[64], sy[64], slen;
    int dx, dy;

    void on_init() {
        slen = 3;
        sx[0] = 5; sy[0] = 5;
        sx[1] = 4; sy[1] = 5;
        sx[2] = 3; sy[2] = 5;
        dx = 0; dy = -1;
    }

    void on_key(int k) {
        if (k == KEY_UP && dy != 1) { dx = 0; dy = -1; }
        if (k == KEY_DOWN && dy != -1) { dx = 0; dy = 1; }
        if (k == KEY_LEFT && dx != 1) { dx = -1; dy = 0; }
        if (k == KEY_RIGHT && dx != -1) { dx = 1; dy = 0; }
    }

    void on_tick() {
        for (int i = slen - 1; i > 0; i--) {
            sx[i] = sx[i - 1];
            sy[i] = sy[i - 1];
        }
        sx[0] += dx;
        sy[0] += dy;
    }

    void on_draw() {
        clear(0x090d14);
        num(10, 10, sx[0], 0x4ade80);
        num(60, 10, sy[0], 0x4ade80);
        for (int i = 0; i < slen; i++) {
            rect(sx[i] * 16, sy[i] * 16, 14, 14, 0x22c55e);
        }
    }
    """
    rc, out, err = run_c(code, keys="0x84", ticks=3)
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert "DRAW num(10,10,8,0x4ade80)" in out, f"Snake head x should be 8!\n{out}"
    assert "DRAW num(60,10,5,0x4ade80)" in out, f"Snake head y should be 5!\n{out}"
    print("PASS Snake game logic (on_init, on_key(0x84), 3x on_tick, on_draw -> head (8,5))")


def test_diagnostics():
    # 1. Missing semicolon on line 3
    code1 = "int main() {\n  int x = 1\n  return x;\n}\n"
    rc, out, _ = run_c(code1)
    assert rc == 2 and "Line 3:" in out and "Expected ';'" in out, f"Bad diag1: rc={rc} {out}"

    # 2. Undefined identifier on line 4
    code2 = "int main() {\n  int a = 1;\n  int b = 2;\n  return a + nope_var;\n}\n"
    rc, out, _ = run_c(code2)
    assert rc == 2 and "Line 4:" in out and "nope_var" in out, f"Bad diag2: rc={rc} {out}"

    # 3. Undefined function called on line 3
    code3 = "int main() {\n  int a = 1;\n  return missing_fn(a);\n}\n"
    rc, out, _ = run_c(code3)
    assert rc == 2 and "Line 3:" in out and "missing_fn" in out, f"Bad diag3: rc={rc} {out}"

    # 4. Nesting depth limit in #define, constant exprs, ternary, and chained assignment
    depth_cases = (
        "#define X " + "(" * 100 + "1" + ")" * 100 + "\nint main() { return X; }",
        "int g = " + "(" * 100 + "1" + ")" * 100 + ";\nint main() { return g; }",
        "int g = " + "~" * 100 + "1;\nint main() { return g; }",
        "int main() { return " + "1 ? 2 : " * 100 + "3; }",
        "int main() { int a = 1; " + "a = " * 100 + "2; return a; }",
    )
    for code in depth_cases:
        rc, out, _ = run_c(code)
        assert rc == 2 and "Nesting depth exceeded" in out, f"Expected depth error: rc={rc} {out}"

    # 5. Local array dimension 32-bit overflow and static empty-string capacity overflow
    for code in (
        "int main() { int a[0x40000001]; return sizeof(a); }",
        "int main() { char a[0x100000001]; return sizeof(a); }",
        "int main() { int a[65536][65536]; return sizeof(a); }",
        'char fill[24560];\nint main() { char *p = ""; return p != 0; }',
    ):
        rc, out, _ = run_c(code)
        assert rc == 2, f"Expected compile error for {code!r}: rc={rc} {out}"
    print("PASS Exact Line N diagnostics (missing ';', undefined var, undefined func, nesting depth, array/string bounds)")


def test_sandbox_safety():
    # 1. Infinite loop -> step limit trap (no hang!)
    rc, out, _ = run_c("int main() { while (1) {} return 0; }")
    assert rc == 3 and "VM_FAULT=1:" in out, f"Expected step limit fault: rc={rc} {out}"

    # 2. Division by zero trap
    rc, out, _ = run_c("int main() { int a = 10; int b = 0; return a / b; }")
    assert rc == 3 and "VM_FAULT=2:" in out, f"Expected div0 fault: rc={rc} {out}"

    # 3. Out-of-bounds array write trap
    rc, out, _ = run_c("int arr[4]; int main() { arr[99999] = 1; return 0; }")
    assert rc == 3 and "VM_FAULT=3:" in out, f"Expected OOB fault: rc={rc} {out}"

    # 4. NULL pointer dereference trap
    rc, out, _ = run_c("int main() { int *p = 0; *p = 42; return 0; }")
    assert rc == 3 and "VM_FAULT=3:" in out, f"Expected NULL OOB fault: rc={rc} {out}"

    # 5. Infinite recursion stack overflow trap
    rc, out, _ = run_c("int f(int x) { return f(x + 1); } int main() { return f(0); }")
    assert rc == 3 and "VM_FAULT=4:" in out, f"Expected stack overflow fault: rc={rc} {out}"

    # 6. INT64_MIN / -1 and % -1 must not raise hardware #DE (SIGFPE) at runtime or compile time
    rc, out, err = run_c("int main() { return ((1 << 30) * (1 << 30) * -8) / -1; }")
    assert rc == 0 and main_ret(out) == -(1 << 63), f"VM INT64_MIN / -1 failed: rc={rc} {out} {err}"

    rc, out, err = run_c("int main() { return ((1 << 30) * (1 << 30) * -8) % -1; }")
    assert rc == 0 and main_ret(out) == 0, f"VM INT64_MIN % -1 failed: rc={rc} {out} {err}"

    rc, out, err = run_c("#define X (((1 << 63) / -1) >> 62)\nint main() { return X; }")
    assert rc == 0 and main_ret(out) == -2, f"#define INT64_MIN / -1 failed: rc={rc} {out} {err}"

    rc, out, err = run_c("int g = ((1 << 63) / -1) >> 62;\nint m = (1 << 63) % -1;\nint main() { return g + m; }")
    assert rc == 0 and main_ret(out) == -2, f"const INT64_MIN /,-1 failed: rc={rc} {out} {err}"

    # 7. memset out-of-bounds and 64-bit wrap-around traps
    for expr in (
        "memset(-64, 0x41, 64)",
        "memset(-1, 0x41, 1)",
        "memset(32768, 0x41, 1)",
    ):
        rc, out, _ = run_c(f"int main() {{ {expr}; return 0; }}")
        assert rc == 3 and "VM_FAULT=3:" in out, f"Expected OOB fault for {expr}: rc={rc} {out}"

    # Valid memset still succeeds
    rc, out, err = run_c(
        "int main() { char b[8]; memset(b, 7, 8); memset(b, 0, 0); return b[0] + b[7]; }"
    )
    assert rc == 0 and main_ret(out) == 14, f"Valid memset failed: rc={rc} {out} {err}"

    # 8. M4: Bulk string/memory built-ins must charge VM step budget proportionally
    #    (60 * 10000 = 600000 byte-steps > 500000 TC_MAX_STEPS, using only ~300 opcodes)
    bulk_dos_cases = (
        (
            "memset",
            "char b[10000]; int main() { int i; for (i = 0; i < 60; i++) memset(b, 65, 10000); return b[0]; }",
        ),
        (
            "strlen",
            "char b[10000]; int main() { int i; int s = 0; memset(b, 65, 9999); b[9999] = 0; "
            "for (i = 0; i < 60; i++) s += strlen(b); return s; }",
        ),
        (
            "strcpy",
            "char a[10000]; char b[10000]; int main() { int i; memset(a, 65, 9999); a[9999] = 0; "
            "for (i = 0; i < 60; i++) strcpy(b, a); return b[0]; }",
        ),
        (
            "strcmp",
            "char a[10000]; char b[10000]; int main() { int i; int s = 0; memset(a, 65, 9999); a[9999] = 0; "
            "memset(b, 65, 9999); b[9999] = 0; for (i = 0; i < 60; i++) s += strcmp(a, b); return s; }",
        ),
    )
    for name, code in bulk_dos_cases:
        rc, out, _ = run_c(code)
        assert rc == 3 and "VM_FAULT=1:" in out, (
            f"Expected step limit fault for bulk {name}: rc={rc} {out}"
        )

    print("PASS Sandbox safety (infinite loop, div-by-zero, INT64_MIN/-1, OOB array, NULL deref, stack overflow, memset bounds, bulk builtin step budget)")


def test_trig_and_draw_builtins():
    # 1. Exact cardinal, diagonal, negative, and wrap-around values for sin256/cos256
    code = r"""
#include <os.h>
int main() {
    if (sin256(0) != 0) return 1;
    if (cos256(0) != 256) return 2;
    if (sin256(64) != 256) return 3;
    if (cos256(64) != 0) return 4;
    if (sin256(128) != 0) return 5;
    if (cos256(128) != -256) return 6;
    if (sin256(192) != -256) return 7;
    if (cos256(192) != 0) return 8;
    if (sin256(32) != 181) return 9;
    if (cos256(32) != 181) return 10;
    if (sin256(-64) != -256) return 11;
    if (cos256(-64) != 0) return 12;
    if (sin256(256 + 64) != 256) return 13;
    int a;
    for (a = 0; a < 256; a++) {
        int s = sin256(a);
        int c = cos256(a);
        int m2 = s * s + c * c;
        if (m2 < 64500 || m2 > 66600) return 100 + a;
        if (cos256(a) != sin256(a + 64)) return 400 + a;
    }
    return 0;
}
"""
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 0, f"sin256/cos256 failed: rc={rc} {out} {err}"

    # 2. line() and circle() compile and emit expected draw syscalls
    draw_code = r"""
#include <os.h>
void on_draw() {
    clear(0x05070d);
    line(10, 20, 110, 80, 0x38bdf8);
    circle(200, 300, 25, 0xf97316);
}
"""
    rc, out, err = run_c(draw_code)
    assert rc == 0, f"line/circle draw failed: rc={rc} {out} {err}"
    assert "DRAW line(10,20,110,80,0x38bdf8)" in out, f"Missing line draw: {out}"
    assert "DRAW circle(200,300,25,0xf97316)" in out, f"Missing circle draw: {out}"

    # 3. Wrong arity must be rejected at compile time
    rc, out, _ = run_c("void on_draw() { line(1, 2, 3, 4); }")
    assert rc == 2 and "COMPILE_ERR:" in out, f"Expected arity error for line: {out}"
    rc, out, _ = run_c("void on_draw() { circle(1, 2, 3); }")
    assert rc == 2 and "COMPILE_ERR:" in out, f"Expected arity error for circle: {out}"

    print("PASS Trig and draw built-ins (sin256, cos256, line, circle)")


def test_high_mileage_math_and_color():
    code = r"""
#include <os.h>
int main() {
    // rgb() with clamping
    if (rgb(0x12, 0x34, 0x56) != 0x123456) return 1;
    if (rgb(-10, 300, 128) != 0x00ff80) return 2;
    if (rgb(255, 0, -999) != 0xff0000) return 3;
    if (rgb(999, 999, 999) != 0xffffff) return 4;

    // clamp()
    if (clamp(5, 0, 10) != 5) return 10;
    if (clamp(-5, 0, 10) != 0) return 11;
    if (clamp(25, 0, 10) != 10) return 12;
    if (clamp(-50, -20, -10) != -20) return 13;
    if (clamp(0, -20, -10) != -10) return 14;
    if (clamp(7, 7, 7) != 7) return 15;

    // isqrt()
    if (isqrt(-100) != 0) return 20;
    if (isqrt(-1) != 0) return 21;
    if (isqrt(0) != 0) return 22;
    if (isqrt(1) != 1) return 23;
    if (isqrt(2) != 1) return 24;
    if (isqrt(3) != 1) return 25;
    if (isqrt(4) != 2) return 26;
    if (isqrt(8) != 2) return 27;
    if (isqrt(9) != 3) return 28;
    if (isqrt(15) != 3) return 29;
    if (isqrt(16) != 4) return 30;
    if (isqrt(10000) != 100) return 31;
    if (isqrt(123456789) != 11111) return 32;
    int m = 1000000;
    if (isqrt(m * m) != 1000000) return 33;
    int h = 1518500249;
    if (isqrt((h * 2 + 1) * (h * 2 + 1)) != (h * 2 + 1)) return 34;

    // atan2_256() cardinal & diagonal angles + huge coords
    if (atan2_256(0, 0) != 0) return 40;
    if (atan2_256(0, 100) != 0) return 41;
    if (atan2_256(100, 100) != 32) return 42;
    if (atan2_256(100, 0) != 64) return 43;
    if (atan2_256(100, -100) != 96) return 44;
    if (atan2_256(0, -100) != 128) return 45;
    if (atan2_256(-100, -100) != 160) return 46;
    if (atan2_256(-100, 0) != 192) return 47;
    if (atan2_256(-100, 100) != 224) return 48;
    if (atan2_256(1000000000, 1000000000) != 32) return 49;

    // Full 256-angle roundtrip with sin256/cos256 (within +/- 1 unit mod 256)
    int a;
    for (a = 0; a < 256; a++) {
        int got = atan2_256(sin256(a), cos256(a));
        int diff = (got - a) & 255;
        if (diff > 1 && diff < 255) return 100 + a;
    }
    return 0;
}
"""
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 0, f"math/color failed: rc={rc} {out} {err}"
    print("PASS High-mileage math & color (rgb, clamp, isqrt, atan2_256)")


def test_high_mileage_strings_and_snprintf():
    code = r"""
#include <os.h>
int main() {
    char buf[64];
    strcpy(buf, "hello");
    char *p = strcat(buf, " world");
    if (p != buf) return 1;
    if (strcmp(buf, "hello world") != 0) return 2;
    strcat(buf, "");
    if (strcmp(buf, "hello world") != 0) return 3;

    // memcpy non-overlapping and overlapping (both directions)
    char a[32];
    strcpy(a, "abcdefghij");
    char *m = memcpy(buf, a, 11);
    if (m != buf) return 4;
    if (strcmp(buf, "abcdefghij") != 0) return 5;
    memcpy(buf + 2, buf, 5); // overlap dst > src -> "ababcdehij"
    if (strcmp(buf, "ababcdehij") != 0) return 6;
    memcpy(buf, buf + 2, 5); // overlap dst < src -> "abcdedehij"
    if (strcmp(buf, "abcdedehij") != 0) return 7;
    memcpy(buf, a, 0); // zero-length no-op
    if (strcmp(buf, "abcdedehij") != 0) return 8;

    // snprintf: plain, %d, %i, %u, %x, %X, %c, %s, %%, widths, zero-pad, left-align
    int n;
    n = snprintf(buf, 64, "plain");
    if (n != 5 || strcmp(buf, "plain") != 0) return 10;

    n = snprintf(buf, 64, "HP:%d/%i %s %c 100%%", 42, -7, "ok", 65);
    if (strcmp(buf, "HP:42/-7 ok A 100%") != 0 || n != 18) return 11;

    n = snprintf(buf, 64, "%02d:%02d:%02d", 9, 5, 3);
    if (strcmp(buf, "09:05:03") != 0 || n != 8) return 12;

    n = snprintf(buf, 64, "%04d|%4d|%-4d", -5, 12, 12);
    if (strcmp(buf, "-005|  12|12  ") != 0 || n != 14) return 13;

    n = snprintf(buf, 64, "0x%06x 0x%X %u", 0x38bdf8, 0xab, 0);
    if (strcmp(buf, "0x38bdf8 0xAB 0") != 0 || n != 15) return 14;

    // Truncation: NUL-terminated at cap-1, returns full untruncated length
    buf[5] = 88;
    n = snprintf(buf, 5, "abcdefg");
    if (n != 7 || strcmp(buf, "abcd") != 0 || buf[5] != 88) return 15;

    // cap == 1 writes only NUL
    n = snprintf(buf, 1, "xyz");
    if (n != 3 || buf[0] != 0) return 16;

    // cap == 0 measures length without touching buffer
    buf[0] = 77;
    n = snprintf(buf, 0, "num=%d", 12345);
    if (n != 9 || buf[0] != 77) return 17;

    return 0;
}
"""
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 0, f"strings/snprintf failed: rc={rc} {out} {err}"

    # Sandbox safety: OOB & step-budget charging for strcat, memcpy, snprintf
    oob_cases = (
        "char a[8]; strcat(0, a)",
        "char a[8]; memcpy(a, 0, 4)",
        "char a[8]; memcpy(a, a, -1)",
        "char a[8]; memcpy(a, a, 40000)",
        "char a[8]; snprintf(a, -1, \"hi\")",
        "char a[8]; snprintf(a, 40000, \"hi\")",
        "char a[8]; snprintf(a, 8, \"%s\", 0)",
    )
    for expr in oob_cases:
        rc, out, _ = run_c(f"int main() {{ {expr}; return 0; }}")
        assert rc == 3 and "VM_FAULT=3:" in out, f"Expected OOB fault for {expr}: rc={rc} {out}"

    dos_cases = (
        (
            "strcat",
            "char a[10000]; char b[8]; int main() { int i; memset(a, 65, 9990); a[9990] = 0; strcpy(b, \"x\"); "
            "for (i = 0; i < 60; i++) { a[9990] = 0; strcat(a, b); } return a[0]; }",
        ),
        (
            "memcpy",
            "char a[10000]; char b[10000]; int main() { int i; for (i = 0; i < 60; i++) memcpy(b, a, 10000); return b[0]; }",
        ),
        (
            "snprintf",
            "char a[10000]; char b[10000]; int main() { int i; memset(a, 65, 9990); a[9990] = 0; "
            "for (i = 0; i < 60; i++) snprintf(b, 10000, \"%s\", a); return b[0]; }",
        ),
    )
    for name, dcode in dos_cases:
        rc, out, _ = run_c(dcode)
        assert rc == 3 and "VM_FAULT=1:" in out, f"Expected step fault for bulk {name}: rc={rc} {out}"

    # Variadic arity checks for snprintf (<3 or >8 args rejected at compile time)
    rc, out, _ = run_c('int main() { char b[8]; snprintf(b, 8); return 0; }')
    assert rc == 2 and "COMPILE_ERR:" in out, f"Expected arity err (<3) for snprintf: {out}"
    rc, out, _ = run_c('int main() { char b[8]; snprintf(b, 8, "%d%d%d%d%d%d", 1, 2, 3, 4, 5, 6); return 0; }')
    assert rc == 2 and "COMPILE_ERR:" in out, f"Expected arity err (>8) for snprintf: {out}"

    print("PASS High-mileage strings & snprintf (strcat, memcpy, snprintf, sandbox safety)")


def test_high_mileage_draw_and_rtc():
    code = r"""
#include <os.h>
int main() {
    if (rtc_hms() != 123456) return 1;
    if (rtc_ymd() != 20261219) return 2;
    return 0;
}
void on_draw() {
    pixel(10, 20, 0x38bdf8);
    fill_circle(100, 120, 30, 0x4ade80);
    fill_tri(10, 20, 50, 80, 90, 30, 0xf59e0b);
}
"""
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 0, f"draw/rtc failed: rc={rc} {out} {err}"
    assert "DRAW pixel(10,20,0x38bdf8)" in out, f"Missing pixel draw: {out}"
    assert "DRAW fill_circle(100,120,30,0x4ade80)" in out, f"Missing fill_circle draw: {out}"
    assert "DRAW fill_tri(10,20,50,80,90,30,0xf59e0b)" in out, f"Missing fill_tri draw: {out}"

    # Compile-time arity checks
    bad_arities = (
        "pixel(1, 2)",
        "fill_circle(1, 2, 3)",
        "fill_tri(1, 2, 3, 4, 5, 6)",
        "rgb(1, 2)",
        "clamp(1, 2)",
        "isqrt(1, 2)",
        "atan2_256(1)",
        "rtc_hms(1)",
        "rtc_ymd(1)",
    )
    for call in bad_arities:
        rc, out, _ = run_c(f"int main() {{ {call}; return 0; }}")
        assert rc == 2 and "COMPILE_ERR:" in out, f"Expected arity err for {call}: {out}"

    print("PASS High-mileage draw & RTC built-ins (pixel, fill_circle, fill_tri, rtc_hms, rtc_ymd)")


def test_includes_selftest_and_capacity():
    # 1. #include "math_ext.h" resolves helper functions, #defines, and calls <os.h> built-ins directly
    math_ext = r"""
    // @desc: fixed-point math helpers
    #define SCALE 256
    int hypot256(int a, int b) {
        return isqrt(a * a + b * b);
    }
    int rot_x(int x, int a) {
        return (x * cos256(a)) / SCALE;
    }
    int fmt_pair(char *buf, int a, int b) {
        return snprintf(buf, 32, "%d,%d", a, b);
    }
    """
    code1 = r"""
    #include <os.h>
    #include "math_ext.h"
    int main() {
        char buf[32];
        int h = hypot256(3, 4);        // 5
        int rx = rot_x(100, 0);        // 100
        int n = fmt_pair(buf, h, rx);  // "5,100" (len 5)
        if (strcmp(buf, "5,100") != 0) return -1;
        return h + rx + n + SCALE;     // 5 + 100 + 5 + 256 = 366
    }
    """
    rc, out, err = run_c(code1, libs={"math_ext.h": math_ext})
    assert rc == 0 and main_ret(out) == 366, f"include math_ext failed: rc={rc}\n{out}\n{err}"

    # 2. Nested includes: app -> ui.h -> math_ext.h
    ui_h = r"""
    #include "math_ext.h"
    int ui_dist(int x, int y) { return hypot256(x, y) + 1; }
    """
    code2 = r"""
    #include "ui.h"
    int main() { return ui_dist(6, 8); }
    """
    rc, out, err = run_c(code2, libs={"math_ext.h": math_ext, "ui.h": ui_h})
    assert rc == 0 and main_ret(out) == 11, f"nested include failed: rc={rc}\n{out}\n{err}"

    # 3. Standalone library compile + lib_selftest() that #includes another library
    lib_with_st = r"""
    #include "math_ext.h"
    int sq_hypot(int a, int b) { int h = hypot256(a, b); return h * h; }
    int lib_selftest() {
        if (sq_hypot(3, 4) != 25) return 1;
        if (rot_x(10, 0) != 10) return 2;
        return 0;
    }
    """
    rc, out, err = run_c(lib_with_st, libs={"math_ext.h": math_ext})
    assert rc == 0 and selftest_ret(out) == 0, f"lib_selftest pass failed: rc={rc}\n{out}\n{err}"

    # Failing lib_selftest (non-zero return)
    rc, out, err = run_c("int lib_selftest() { return 7; }")
    assert rc == 0 and selftest_ret(out) == 7, f"lib_selftest non-zero failed: rc={rc}\n{out}\n{err}"

    # Faulting lib_selftest (div0 sandbox isolation)
    rc, out, err = run_c("int lib_selftest() { int z = 0; return 10 / z; }")
    assert rc == 3 and "VM_FAULT=2:" in out, f"lib_selftest div0 fault failed: rc={rc}\n{out}\n{err}"

    # 4. Double include & circular include (a.h -> b.h -> a.h) succeed idempotently
    a_h = '#include "b.h"\nint fa() { return 10; }\n'
    b_h = '#include "a.h"\nint fb() { return 20; }\n'
    code_circ = '#include "a.h"\n#include "a.h"\n#include "b.h"\nint main() { return fa() + fb(); }\n'
    rc, out, err = run_c(code_circ, libs={"a.h": a_h, "b.h": b_h})
    assert rc == 0 and main_ret(out) == 30, f"circular/double include failed: rc={rc}\n{out}\n{err}"

    # 5. Missing include -> exact Line N error
    code_miss = '#include <os.h>\n#include "nope.h"\nint main() { return 0; }\n'
    rc, out, _ = run_c(code_miss)
    assert rc == 2 and "Line 2: Unknown include 'nope.h'" in out, f"missing include diag wrong: rc={rc}\n{out}"

    # 6. Depth > 4 nested chain -> Include depth exceeded
    depth_libs = {
        "l1.h": '#include "l2.h"\nint f1() { return f2() + 1; }\n',
        "l2.h": '#include "l3.h"\nint f2() { return f3() + 1; }\n',
        "l3.h": '#include "l4.h"\nint f3() { return f4() + 1; }\n',
        "l4.h": '#include "l5.h"\nint f4() { return f5() + 1; }\n',
        "l5.h": "int f5() { return 1; }\n",
    }
    rc, out, _ = run_c('#include "l1.h"\nint main() { return f1(); }\n', libs=depth_libs)
    assert rc == 2 and "Include depth exceeded" in out, f"depth error wrong: rc={rc}\n{out}"

    # Depth == 4 succeeds cleanly!
    depth4_libs = dict(depth_libs)
    depth4_libs["l4.h"] = "int f4() { return 1; }\n"
    rc, out, err = run_c('#include "l1.h"\nint main() { return f1(); }\n', libs=depth4_libs)
    assert rc == 0 and main_ret(out) == 4, f"depth 4 failed: rc={rc}\n{out}\n{err}"

    # 7. Capacity bump: > 64 functions, > 64 #defines, and > 4096 bytecode ops compile & run!
    defs = "\n".join(f"#define D{i} {i}" for i in range(80))
    fns = "\n".join(f"int fn{i}(int x) {{ return x + D{i}; }}" for i in range(75))
    body_stmts = "\n".join(f"    s += fn{i % 75}(1);" for i in range(600))
    big_code = f"{defs}\n{fns}\nint main() {{\n    int s = 0;\n{body_stmts}\n    return s;\n}}\n"
    rc, out, err = run_c(big_code)
    assert rc == 0, f"capacity test failed: rc={rc}\n{out}\n{err}"
    ops = int(out.splitlines()[0].split("ops=")[1])
    assert ops > 4096, f"Expected > 4096 ops to exercise 64KiB buffer, got {ops}"
    expected = sum((i % 75) + 1 for i in range(600))
    assert main_ret(out) == expected, f"capacity result mismatch: got {main_ret(out)}, expected {expected}"
    print(f"PASS Phase 1.2 (#include, nested/circular/missing/depth, lib_selftest, capacity ops={ops})")


def test_on_tool_and_tool_out():
    # 1. Basic on_tool(char *arg) + multiple tool_out calls + return value
    code = r"""
    #include <os.h>
    int count = 0;
    void on_init() { count = 10; }
    int on_tool(char *arg) {
        char buf[64];
        count += 1;
        int n1 = tool_out("ARG=");
        int n2 = tool_out(arg);
        snprintf(buf, 64, " CNT=%d", count);
        int n3 = tool_out(buf);
        return n1 + n2 + n3;
    }
    """
    rc, out, err = run_c(code, tool_args=["hello", "world"])
    assert rc == 0, f"on_tool failed: rc={rc}\n{out}\n{err}"
    lines = [ln for ln in out.splitlines() if ln.startswith("TOOL_OK")]
    assert len(lines) == 2, f"Expected 2 TOOL_OK lines:\n{out}"
    assert lines[0] == "TOOL_OK ret=16 len=16 out=ARG=hello CNT=11", lines[0]
    assert lines[1] == "TOOL_OK ret=16 len=16 out=ARG=world CNT=12", lines[1]

    # 2. Truncation at small capture cap (cap=12 -> 11 chars + NUL)
    rc, out, err = run_c(code, tool_args=["abcdefghij"], tool_cap=12)
    assert rc == 0, f"on_tool trunc failed: rc={rc}\n{out}\n{err}"
    assert "TOOL_OK ret=11 len=11 out=ARG=abcdefg" in out, out

    # 3. Large globals boundary: globals filling TC_DATA_STATIC_MAX - 16 -> 32-byte arg fails with TC_FAULT_OOB without corrupting globals
    big_glob = r"""
    char pad[24540];
    int canary = 0x123456;
    int on_tool(char *arg) {
        char b[32];
        snprintf(b, 32, "%d", canary);
        tool_out(b);
        return 0;
    }
    """
    rc, out, err = run_c(big_glob, tool_args=["X" * 32, "ok"])
    assert rc == 0, f"big_glob test failed: rc={rc}\n{out}\n{err}"
    assert "TOOL_FAULT=3 err=Tool arg does not fit" in out, out
    # Second call with short arg still sees untouched canary!
    assert "TOOL_OK ret=0 len=7 out=1193046" in out, out

    # 4. Calling tool_out from main() when capture is inactive is a safe no-op returning 0
    rc, out, err = run_c('int main() { return tool_out("ignored"); }')
    assert rc == 0 and main_ret(out) == 0, f"inactive tool_out failed: rc={rc}\n{out}\n{err}"

    # 5. Sandbox safety: tool_out(0) -> VM_FAULT=3 (OOB)
    rc, out, _ = run_c("int main() { return tool_out(0); }")
    assert rc == 3 and "VM_FAULT=3:" in out, f"tool_out(0) OOB failed: rc={rc}\n{out}"

    # 6. Sandbox safety: bulk tool_out step budget -> VM_FAULT=1
    bulk_to = (
        "char big[10000]; int on_tool(char *arg) { int i; memset(big, 65, 9999); big[9999] = 0; "
        "for (i = 0; i < 60; i++) tool_out(big); return 0; }"
    )
    rc, out, _ = run_c(bulk_to, tool_args=[""])
    assert rc == 0 and "TOOL_FAULT=1 " in out, f"bulk tool_out step budget failed: rc={rc}\n{out}"

    # 7. Faulting on_tool preserves partial output and cleans up tc_tool_out_ptr
    flt_to = r"""
    int on_tool(char *arg) {
        tool_out("PARTIAL:");
        int z = 0;
        return 1 / z;
    }
    """
    rc, out, _ = run_c(flt_to, tool_args=["x"])
    assert rc == 0 and "TOOL_FAULT=2 " in out and "len=8 out=PARTIAL:" in out, out

    # 8. Compile-time arity checks for tool_out() and tool_out(a, b)
    for bad in ('int main() { tool_out(); return 0; }', 'int main() { tool_out("a", "b"); return 0; }'):
        rc, out, _ = run_c(bad)
        assert rc == 2 and "COMPILE_ERR:" in out, f"Expected arity err for {bad}: {out}"

    print("PASS Phase 2.1 (on_tool, tool_out, stateful globals, arg OOB guard, truncation, sandbox safety)")


def test_tier3_structs_and_builtins():
    # 1. Global/local structs, arrays, pointers, ->, nested structs, sizeof, #include library
    geom_h = r"""
    struct Vec {
        int x;
        int y;
        char tag[12];
    };
    struct Box {
        struct Vec lo;
        struct Vec hi;
    };
    int vec_dot(struct Vec *a, struct Vec *b) {
        return a->x * b->x + a->y * b->y;
    }
    int lib_selftest() {
        struct Vec u;
        u.x = 3; u.y = 4;
        return (vec_dot(&u, &u) == 25 && sizeof(struct Vec) == 20) ? 0 : 1;
    }
    """
    app = r"""
    #include "geom.h"
    struct Vec g_pts[4];
    struct Box g_box;

    int main() {
        if (sizeof(struct Vec) != 20) return 1;
        if (sizeof(struct Vec *) != 4) return 2;
        if (sizeof(g_pts) != 80) return 3;
        if (sizeof(g_box) != 40) return 4;

        struct Vec local_v;
        local_v.x = 10;
        local_v.y = 20;
        strcpy(local_v.tag, "hero");

        struct Vec *p = &local_v;
        p->x += 5;
        if (local_v.x != 15 || strcmp(p->tag, "hero") != 0) return 5;

        g_pts[2].x = 7;
        g_pts[2].y = 9;
        strcpy(g_pts[2].tag, "p2");
        struct Vec *q = g_pts;
        q += 2;
        if (q->x != 7 || q->y != 9 || q->tag[1] != '2') return 6;
        if (vec_dot(p, q) != 15 * 7 + 20 * 9) return 7;

        g_box.lo.x = -5;
        g_box.hi.y = 42;
        struct Box *bp = &g_box;
        if (bp->lo.x != -5 || bp->hi.y != 42) return 8;
        return 0;
    }
    """
    rc, out, err = run_c(app, libs={"geom.h": geom_h})
    assert rc == 0 and main_ret(out) == 0, f"structs failed: rc={rc}\n{out}\n{err}"

    # 2. Tier 3 built-ins: min, max, fp_mul, fp_div, atoi, strncmp, memcmp
    bi_code = r"""
    int main() {
        if (min(-10, 5) != -10 || min(7, 3) != 3) return 1;
        if (max(-10, 5) != 5 || max(7, 3) != 7) return 2;
        // Q16.16: 1.5 = 98304, 2.5 = 163840 -> 3.75 = 245760
        if (fp_mul(98304, 163840) != 245760) return 3;
        // Large Q16.16 multiply that would overflow 32-bit int (1000.0 * 100.0 = 100000.0)
        if (fp_mul(1000 * 65536, 100 * 65536) != 100000 * 65536) return 4;
        // Negative fp_mul & fp_div: (-3.75) / 1.5 = -2.5 (-163840)
        if (fp_div(-245760, 98304) != -163840) return 5;
        if (atoi("  -42abc") != -42 || atoi("+123") != 123 || atoi("0") != 0) return 6;
        if (strncmp("hello", "help", 3) != 0) return 7;
        if (strncmp("hello", "help", 4) >= 0) return 8;
        if (strncmp("abc", "xyz", 0) != 0) return 9;
        char b1[4] = {1, 0, 10, 20};
        char b2[4] = {1, 0, 15, 20};
        if (memcmp(b1, b2, 2) != 0) return 10;
        if (memcmp(b1, b2, 3) >= 0) return 11;
        if (memcmp(b1, b2, 0) != 0) return 12;
        return 0;
    }
    """
    rc, out, err = run_c(bi_code)
    assert rc == 0 and main_ret(out) == 0, f"tier3 builtins failed: rc={rc}\n{out}\n{err}"

    # 3. Safety & diagnostics: fp_div by 0, OOB atoi/memcmp, 16* pointer depth (BUGS L1), bad struct ops
    rc, out, _ = run_c("int main() { return fp_div(65536, 0); }")
    assert rc == 3 and "VM_FAULT=2:" in out, f"fp_div(0) fault failed: rc={rc}\n{out}"

    rc, out, _ = run_c("int main() { return atoi(0); }")
    assert rc == 3 and "VM_FAULT=3:" in out, f"atoi(0) OOB failed: rc={rc}\n{out}"

    rc, out, _ = run_c('int main() { return memcmp("ab", -16, 32); }')
    assert rc == 3 and "VM_FAULT=3:" in out, f"memcmp wrap OOB failed: rc={rc}\n{out}"

    for bad_src in (
        "int ****************p; int main() { return 0; }",  # BUGS L1: 16 pointer stars
        "struct A { int x; }; int main() { struct A a; return a.nope; }",
        "struct A { int x; }; int main() { struct A a; return a->x; }",
        "struct A { int x; }; int main() { struct A a; struct A *p = &a; return p.x; }",
        "struct A { int x; }; int main() { struct A a; struct A b; a = b; return 0; }",
    ):
        rc, out, _ = run_c(bad_src)
        assert rc == 2 and "COMPILE_ERR:" in out, f"Expected compile error for {bad_src!r}: rc={rc}\n{out}"

    print("PASS Tier 3 (structs, ., ->, nested structs, sizeof, min/max/fp_mul/fp_div/atoi/strncmp/memcmp, L1 ptr depth)")


if __name__ == "__main__":
    test_arithmetic_and_precedence()
    test_constant_operator_precedence()
    test_sizeof_string_literals()
    test_unsigned_char_casts()
    test_control_flow_and_switch()
    test_recursion_and_forward_calls()
    test_arrays_pointers_strings()
    test_global_string_initializers()
    test_partial_local_initializers()
    test_local_string_embedded_nuls()
    test_nested_initializer_rows()
    test_sparse_global_initializer_rows()
    test_global_initializer_capacity()
    test_interactive_calculator()
    test_snake_game()
    test_diagnostics()
    test_sandbox_safety()
    test_trig_and_draw_builtins()
    test_high_mileage_math_and_color()
    test_high_mileage_strings_and_snprintf()
    test_high_mileage_draw_and_rtc()
    test_includes_selftest_and_capacity()
    test_on_tool_and_tool_out()
    test_tier3_structs_and_builtins()
    print("ALL TINY_C TESTS PASS")
