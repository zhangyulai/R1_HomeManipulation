"""Desktop and mobile offline interaction checks for the clutter evidence."""

from html.parser import HTMLParser
from contextlib import contextmanager
from shutil import rmtree
from unittest.mock import patch

from field.tests import page as chrome
from scripts.safety import guard, inside
from scripts.check_media import require

CHECKS = r"""(async () => {
 const all = q => Array.from(document.querySelectorAll(q));
 const check = (ok,label) => { if(!ok) throw Error(label) };
 const checkLayout=()=>check(document.documentElement.scrollWidth <= innerWidth+1,'overflow');
 checkLayout();
 for(const a of all("nav a")){a.click();check(document.querySelector(a.hash),'anchor');}
 const figs=all('figure'),images=all('figure img'),modal=document.querySelector('dialog');
 check(figs.length===images.length && figs.length>0,'inspection pairs');
 for(const img of images) {
   img.scrollIntoView({block:'center'});
   await Promise.race([img.decode(),new Promise((_,reject)=>setTimeout(()=>reject(Error('image timeout')),5000))]);
   check(img.naturalWidth===960&&img.naturalHeight===540,'shape');
   img.click();
   check(modal.open&&modal.querySelector('img').src===img.src,'enlargement');
   modal.querySelector('img').click();
   check(!modal.open,'close modal');
   checkLayout()
 }
 const opt=document.getElementById('overlay');
 for(let i=0;i<2;i++){
   opt.click();
   check(all('figure svg').every(s=>(getComputedStyle(s).display!=='none')===opt.checked),'toggle');
 }
 return {width:innerWidth,photos:images.length,boxes:all('figure svg rect').length}
})()"""


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs)["href"]
            if not href.startswith("#"):
                require(inside("outputs/reports/" + href).is_file(), href)


def main():
    guard()
    p = inside("outputs/reports/v6_clutter.html")
    Links().feed(p.read_text())
    root = inside(".tmp/v6")
    root.mkdir(exist_ok=True)

    @contextmanager
    def scratch(*args, **kwargs):
        # Keep the Unix-domain socket pathname within Chrome's 107-byte limit.
        folder = inside(root / "clutter")
        folder.mkdir(mode=0o700, exist_ok=False)
        try:
            yield str(folder)
        finally:
            rmtree(inside(folder))

    with patch.multiple(
        chrome, TemporaryDirectory=scratch, CHECKS=CHECKS
    ), chrome.chrome() as browser:
        for w, h in ((1440, 960), (390, 844)):
            print("PASS", browser.test(p.as_uri(), w, h, w < 500))


if __name__ == "__main__":
    main()
