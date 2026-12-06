from pathlib import Path

p = Path(__file__).with_name("run_all.py")
text = p.read_text(encoding="utf-8")
lines = text.splitlines()
print("L50", repr(lines[49]))
print("L76", repr(lines[75]))
# argparse dest from --fill-mismatches is fill_mismatches
# bug was args.fill_mismatches (typo fill vs fill) — normalize both to fill_mismatches
fixed = text.replace("args.fill_mismatches", "args.fill_mismatches")
# Explicit: wrong attr often is 'fill' misspelled as something else — force correct name
import re

fixed2 = re.sub(
    r"args\.[a-z]+_mismatches",
    "args.fill_mismatches",
    text,
)
# Also ensure flag string is --fill-mismatches
fixed2 = fixed2.replace("--fill-mismatches", "--fill-mismatches")
# Wait - use exact intended strings:
intended_flag = "--fill-mismatches"
intended_attr = "args.fill_mismatches"

# Detect actual substrings around mismatches
for i, line in enumerate(lines, 1):
    if "mismatch" in line:
        # find token before _mismatches
        m = re.search(r"(args\.)?([A-Za-z]+)_mismatches|--([A-Za-z]+)-mismatches", line)
        if m:
            print(i, "groups", m.groups(), "ords_prefix", [hex(ord(c)) for c in (m.group(2) or m.group(3) or "")])

# Force rewrite of the if-line and argparse line
out_lines = []
for line in lines:
    if 'ap.add_argument("--' in line and "mismatches" in line:
        out_lines.append('    ap.add_argument("--fill-mismatches", action="store_true",')
    elif "04_parity" in line and "mismatches" in line:
        out_lines.append('        if name == "04_parity" and args.fill_mismatches:')
    elif 'extra.append("--' in line and "mismatches" in line:
        out_lines.append('            extra.append("--fill-mismatches")')
    else:
        out_lines.append(line)
p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
print("rewrote run_all.py mismatch attrs to fill_mismatches")
