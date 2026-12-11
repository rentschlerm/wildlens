"""Inline every region pack from regions/*.json into web/index.html."""
import json, glob, re, pathlib
root = pathlib.Path(__file__).parent
regions = [json.loads(pathlib.Path(f).read_text(encoding="utf-8")) for f in sorted(glob.glob(str(root / "regions/*.json")))]
data = json.dumps(regions, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
page = (root / "web/index.html").read_text(encoding="utf-8")
block = '<!--REGIONS-->\n<script id="regions">window.WL_REGIONS=' + data + ';</script>\n<!--/REGIONS-->'
page, n = re.subn(r"<!--REGIONS-->.*?<!--/REGIONS-->", lambda m: block, page, flags=re.S)
assert n == 1
(root / "web/index.html").write_text(page, encoding="utf-8")
print(f"{len(regions)} region(s), {sum(len(r['species']) for r in regions)} species, {len(page)//1024} KB")
