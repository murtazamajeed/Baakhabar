# GUI redesign: plan (Phase 0, manzoori baqi)

App ka koi code nahi badla. Tasveerein isi folder mein hain (1366x768). Un ke
time aur percentage **sample** hain. Yahan Segoe UI nahi, is liye tasveeron mein
Inter font hai.

## Code parh kar jo mila
1. **Mic band ho to app chup rehti hai.** `live.py` ka loop data na aane par bas
   intezar karta rehta hai, koi warning nahi. (Phase 2)
2. **Beep screen ko rok deta hai.** `_raise_alert` mein `winsound.Beep` flash se
   pehle chalta hai aur GUI ko taqreeban aadha second rokta hai. (Phase 2)
3. **About ki accuracy purani lagti hai.** App `summary.json` se ESC-50 96.0% aur
   FSD50K 88.8% dikhati hai. Maujooda `classifier.npz` saved test data par 95.25%
   aur 89.31% deta hai (README ke mutabiq). Har sound ki "tested accuracy" bhi
   usi purani file se aati hai.
4. **Rang:** text ke rang theek hain. Do jagah kami hai (light theme): accent ka
   focus ring `card_alt` par 2.99 aur `accent_soft` par 2.58 hai (3 chahiye).
   `input_border` aur `warning` bhi `accent_soft` par thore kam hain, is liye
   wahan input ya warning text nahi rakha jayega.
5. **"Not sure" awaazein history mein save nahi hoteen** (sirf sure, alert aur
   unknown). Is liye event stream mein "Not sure" wali line nahi aayegi.

## Har purana feature kahan jayega
| Feature | Nayi jagah |
|---|---|
| Start/Stop, mic chunna, theme | Top bar (har page par) |
| Current sound, "Not sure", doosre mumkina jawab, photo | Monitor |
| Level meter, event log, export, clear | Monitor |
| Teach this sound, Wrong answer | Monitor, File Analysis |
| File kholna, drag and drop, play, seek, timeline, PDF, Space aur Ctrl+O | File Analysis |
| History: search, period, delete, CSV, file dobara kholna | Events |
| Daily report aur uska CSV | Reports |
| Categories: search, group, photo, accuracy, kitni baar suna | Sound Library |
| Taught sounds, Forget | Sound Library, apna tab |
| Alerts on, beep, flash, har sound on/off | Alert Rules |
| Not sure limit, ignore groups | Settings, Detection |
| Wind filter | Settings, Audio |
| Data folder, reset | Settings, Data |
| Model ke results, credits, hadein | Settings, About (CNN14 wale "old" likhe honge) |

## Phases (har ek alag branch aur PR)
1. **Theme aur dhancha:** `ui/theme.py` mein aap ke rang, SVG icons, mushtarka
   components, sidebar, top bar, status bar. Purane pages naye dhanche mein
   chalte rahenge. Test: rang ka contrast.
2. **Monitor aur alerts:** naqshe wala Monitor, resizable panels, mic-ruk-gaya
   warning aur reconnect, pehle screen par alert phir beep (alag thread),
   15 s ke baad thehra hua flash aur alerts ki list, band karte waqt tray ka
   sawal. Tests: mic rukna, alert list.
3. **Events, File Analysis, Reports.** Test: purani history aur settings chalti
   rahein.
4. **Sound Library, Alert Rules, Settings, pehli baar ki guide.** Aakhir mein
   purane UI code ki list dikha kar hataunga.

Testing: `unittest` (nayi dependency nahi), off-screen nakli mic, dono themes,
1100x760, 1366x768, 1920x1080, GUI ke jawab dene ke waqt ki naap, aur aap ke
liye Windows checklist. Windows aur asli mic main test nahi kar sakta.

Nahi badlega: models, training, classifier files, `baakhabar_extra.py`, alert
limits.

## Icons
Lucide (ISC licence; kuch icons Feather se, MIT). Sirf istemal hone wali SVG
files aur un ka LICENSE repo mein aayega. Qt ka SvgRenderer PySide6 mein pehle
se hai, nayi dependency nahi.

## Aap ke faisle
1. Accuracy wali purani file theek karun (alag chhota PR)? Is se screen ke
   number badlenge. Meri rai: haan.
2. Light theme ka focus ring `text` rang ka kar doon? Rang wahi rahenge.
   Meri rai: haan.
3. "Acknowledge" sirf chalti session mein yaad rahe, ya history mein bhi save
   ho (naya column; purani history chalti rahegi)? Meri rai: save ho.
4. Flash aur beep sab sounds ke liye ek hi setting (jaise abhi), ya har sound
   ki alag (naya feature)? Meri rai: ek hi.
5. Siren, glass breaking, baby crying waghera abhi doosre groups mein hain.
   Alert Rules mein inhein "Alerts & safety" ke neeche dikhaun (sirf dikhane ke
   liye)? Meri rai: haan.
6. Aap ke naqshe mein mic aur theme top bar mein bhi hain aur Settings mein
   bhi. Pehle aap ne dohrao se mana kiya tha. Dono jagah rakhun? Meri rai:
   sirf top bar.
