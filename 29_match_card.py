"""
29_match_card.py — reusable cream "MATCH PREDICTION" card for any knockout tie.

Reads knockout/r32_predictions.csv (frozen model W/D/L + advance) and
knockout/r32_scorers.csv (watch players) and renders a shareable PNG in the same
template as france_senegal_card. Parametrised by match number so every knockout
match card is one command.

    python3 29_match_card.py 73            # -> knockout/cards/m73_card.png
    python3 29_match_card.py 73 76 77      # several at once

Needs: cairosvg, fonts Lato + DejaVu (already used for the other cards).
"""
import os, sys
import pandas as pd
import cairosvg

# stylised national colours (vertical stripes); fallback = olive roundel + code.
FLAGS = {
 "South Africa": ["#007749","#FFB81C","#DE3831","#000000"], "Canada": ["#FF0000","#FFFFFF","#FF0000"],
 "Germany": ["#000000","#DD0000","#FFCE00"], "Paraguay": ["#D52B1E","#FFFFFF","#0038A8"],
 "Netherlands": ["#AE1C28","#FFFFFF","#21468B"], "Morocco": ["#C1272D","#006233","#C1272D"],
 "Brazil": ["#009C3B","#FFDF00","#002776"], "Japan": ["#FFFFFF","#BC002D","#FFFFFF"],
 "France": ["#0055A4","#FFFFFF","#EF4135"], "Sweden": ["#006AA7","#FECC00","#006AA7"],
 "Ivory Coast": ["#F77F00","#FFFFFF","#009E60"], "Norway": ["#BA0C2F","#FFFFFF","#00205B"],
 "Mexico": ["#006847","#FFFFFF","#CE1126"], "Ecuador": ["#FFDD00","#034EA2","#ED1C24"],
 "England": ["#FFFFFF","#CE1124","#FFFFFF"], "DR Congo": ["#007FFF","#F7D618","#CE1021"],
 "United States": ["#B22234","#FFFFFF","#3C3B6E"], "Bosnia and Herzegovina": ["#002395","#FECB00","#002395"],
 "Belgium": ["#000000","#FAE042","#ED2939"], "Senegal": ["#00853F","#FDEF42","#E31B23"],
 "Portugal": ["#006600","#FF0000"], "Croatia": ["#FF0000","#FFFFFF","#171796"],
 "Spain": ["#AA151B","#F1BF00","#AA151B"], "Austria": ["#ED2939","#FFFFFF","#ED2939"],
 "Switzerland": ["#FF0000","#FFFFFF","#FF0000"], "Algeria": ["#006233","#FFFFFF","#D21034"],
 "Argentina": ["#74ACDF","#FFFFFF","#74ACDF"], "Cape Verde": ["#003893","#FFFFFF","#CF2027"],
 "Colombia": ["#FCD116","#003893","#CE1126"], "Ghana": ["#CE1126","#FCD116","#006B3F"],
 "Australia": ["#00008B","#FFFFFF","#E4002B"], "Egypt": ["#CE1126","#FFFFFF","#000000"],
}
DISPLAY = {"United States":"USA", "Bosnia and Herzegovina":"BOSNIA", "South Africa":"S. AFRICA",
           "DR Congo":"DR CONGO", "Ivory Coast":"IVORY COAST", "Cape Verde":"CAPE VERDE"}

def disp(t): return DISPLAY.get(t, t).upper()
def fsize(name):
    n = len(name)
    return 74 if n <= 7 else 62 if n <= 9 else 52

def flag(cx, cy, r, team):
    cols = FLAGS.get(team)
    cid = f"c{cx}{cy}"
    out = [f'<clipPath id="{cid}"><circle cx="{cx}" cy="{cy}" r="{r}"/></clipPath>',
           f'<g clip-path="url(#{cid})">']
    if cols:
        w = (2 * r) / len(cols)
        x = cx - r
        for c in cols:
            out.append(f'<rect x="{x:.1f}" y="{cy-r}" width="{w:.1f}" height="{2*r}" fill="{c}"/>')
            x += w
    else:
        out.append(f'<rect x="{cx-r}" y="{cy-r}" width="{2*r}" height="{2*r}" fill="#5d6e2c"/>'
                   f'<text x="{cx}" y="{cy+8}" font-family="Lato" font-weight="900" font-size="26" '
                   f'fill="#fff" text-anchor="middle">{team[:3].upper()}</text>')
    out.append("</g>")
    out.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#e9e4d4" stroke-width="5"/>')
    return "".join(out)

def bar(x, frac, color):
    full = 250
    return (f'<rect x="{x}" y="615" width="{full}" height="20" rx="10" fill="#dcd7c6"/>'
            f'<rect x="{x}" y="615" width="{full*frac:.0f}" height="20" rx="10" fill="{color}"/>')

def card(m, sc):
    h, a = m["home"], m["away"]
    ph, pd_, pa = m["p_home_90"], m["p_draw_90"], m["p_away_90"]
    advh, adva = m["adv_home"], m["adv_away"]
    fav = h if advh >= adva else a
    wh = sc[(sc["match"] == m["match"]) & (sc["team"] == h) & (sc["is_watch"] == 1)]
    wa = sc[(sc["match"] == m["match"]) & (sc["team"] == a) & (sc["is_watch"] == 1)]
    watch_h = wh.iloc[0]["player"] if len(wh) else ""
    watch_a = wa.iloc[0]["player"] if len(wa) else ""
    note1 = f"{fav} are the model's pick to advance ({max(advh,adva):.0%})."
    note2 = f"Watch: {watch_h} v {watch_a}."
    S = []
    S.append('<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1010" viewBox="0 0 1200 1010">')
    S.append('<rect width="1200" height="1010" rx="26" fill="#f1ecdd"/>')
    S.append('<g transform="translate(70,58)"><circle cx="22" cy="20" r="20" fill="none" stroke="#5d6e2c" stroke-width="5"/><rect x="14" y="38" width="16" height="20" fill="#5d6e2c"/><rect x="6" y="58" width="32" height="8" rx="2" fill="#5d6e2c"/></g>')
    S.append('<text x="120" y="58" font-family="Lato" font-weight="900" font-size="26" fill="#5d6e2c">WORLD</text><text x="120" y="86" font-family="Lato" font-weight="900" font-size="26" fill="#5d6e2c">CUP</text><text x="120" y="114" font-family="Lato" font-weight="900" font-size="26" fill="#5d6e2c">2026</text>')
    S.append('<line x1="238" y1="34" x2="238" y2="120" stroke="#5d6e2c" stroke-width="3"/>')
    S.append('<text x="700" y="90" font-family="Lato" font-weight="900" font-size="82" fill="#1c1b17" text-anchor="middle" textLength="800" lengthAdjust="spacingAndGlyphs" letter-spacing="1">MATCH PREDICTION</text>')
    S.append('<line x1="330" y1="150" x2="410" y2="150" stroke="#5d6e2c" stroke-width="3"/><line x1="990" y1="150" x2="1070" y2="150" stroke="#5d6e2c" stroke-width="3"/>')
    S.append('<text x="700" y="160" font-family="DejaVu Sans" font-weight="bold" font-size="26" fill="#5d6e2c" text-anchor="middle" letter-spacing="2">ROUND OF 32 · PRE-KICKOFF</text>')
    S.append('<text x="1135" y="150" font-family="Lato" font-weight="900" font-size="26" fill="#5d6e2c" text-anchor="end">@keshavojha</text>')
    S.append('<rect x="40" y="205" width="1120" height="600" rx="22" fill="#f7f4ea" stroke="#d7d2c0" stroke-width="2"/>')
    S.append(flag(150, 300, 62, h))
    S.append(flag(1050, 300, 62, a))
    S.append(f'<text x="245" y="318" font-family="Lato" font-weight="900" font-size="{fsize(disp(h))}" fill="#1c1b17">{disp(h)}</text>')
    S.append('<text x="600" y="312" font-family="Lato" font-weight="900" font-size="40" fill="#5d6e2c" text-anchor="middle">VS</text>')
    S.append(f'<text x="955" y="318" font-family="Lato" font-weight="900" font-size="{fsize(disp(a))}" fill="#1c1b17" text-anchor="end">{disp(a)}</text>')
    S.append('<line x1="80" y1="395" x2="1120" y2="395" stroke="#d7d2c0" stroke-width="2"/>')
    # three columns
    S.append(f'<text x="270" y="465" font-family="DejaVu Sans" font-weight="bold" font-size="26" fill="#5d6e2c" text-anchor="middle" letter-spacing="2">{disp(h)} WIN</text>')
    S.append(f'<text x="270" y="575" font-family="Lato" font-weight="900" font-size="100" fill="#5d6e2c" text-anchor="middle">{ph*100:.0f}<tspan font-size="52">%</tspan></text>')
    S.append(bar(145, ph, "#5d6e2c"))
    S.append('<text x="600" y="465" font-family="DejaVu Sans" font-weight="bold" font-size="26" fill="#6f6f6f" text-anchor="middle" letter-spacing="2">DRAW</text>')
    S.append(f'<text x="600" y="575" font-family="Lato" font-weight="900" font-size="100" fill="#6f6f6f" text-anchor="middle">{pd_*100:.0f}<tspan font-size="52">%</tspan></text>')
    S.append(bar(475, pd_, "#6f6f6f"))
    S.append(f'<text x="930" y="465" font-family="DejaVu Sans" font-weight="bold" font-size="26" fill="#5d6e2c" text-anchor="middle" letter-spacing="2">{disp(a)} WIN</text>')
    S.append(f'<text x="930" y="575" font-family="Lato" font-weight="900" font-size="100" fill="#5d6e2c" text-anchor="middle">{pa*100:.0f}<tspan font-size="52">%</tspan></text>')
    S.append(bar(805, pa, "#5d6e2c"))
    S.append('<line x1="435" y1="430" x2="435" y2="650" stroke="#d7d2c0" stroke-width="2"/><line x1="765" y1="430" x2="765" y2="650" stroke="#d7d2c0" stroke-width="2"/>')
    # model-sees panel
    S.append('<rect x="70" y="678" width="1060" height="105" rx="16" fill="#ebe6d6"/>')
    S.append('<g transform="translate(140,730)" stroke="#5d6e2c" stroke-width="4" fill="none"><circle cx="0" cy="0" r="26"/><circle cx="0" cy="0" r="11"/><line x1="0" y1="-34" x2="0" y2="-20"/><line x1="0" y1="20" x2="0" y2="34"/><line x1="-34" y1="0" x2="-20" y2="0"/><line x1="20" y1="0" x2="34" y2="0"/></g>')
    S.append('<text x="195" y="715" font-family="Lato" font-weight="900" font-size="24" fill="#5d6e2c">WHAT THE MODEL SEES</text>')
    S.append(f'<text x="195" y="745" font-family="DejaVu Sans" font-size="19" fill="#1c1b17">{note1}</text>')
    S.append(f'<text x="195" y="770" font-family="DejaVu Sans" font-size="19" fill="#1c1b17">{note2}</text>')
    S.append('<text x="600" y="858" font-family="Lato" font-weight="900" font-size="26" fill="#5d6e2c" text-anchor="middle" letter-spacing="1">PROBABILITIES, NOT PREDICTIONS.</text>')
    S.append('<text x="600" y="905" font-family="DejaVu Sans" font-weight="bold" font-size="20" fill="#6f6f6f" text-anchor="middle" letter-spacing="4">@keshavojha</text>')
    S.append('<line x1="300" y1="899" x2="470" y2="899" stroke="#cfc9b6" stroke-width="2" stroke-dasharray="2,6"/><line x1="730" y1="899" x2="900" y2="899" stroke="#cfc9b6" stroke-width="2" stroke-dasharray="2,6"/>')
    S.append(f'<text x="600" y="965" font-family="DejaVu Sans" font-size="16" fill="#6f6f6f" text-anchor="middle">posted before kickoff   ·   advance: {disp(h)} {advh:.0%} / {disp(a)} {adva:.0%}   ·   likely score {m["ml_score"]}</text>')
    S.append('</svg>')
    return "".join(S)

def main(nums):
    pred = pd.read_csv("knockout/r32_predictions.csv")
    sc = pd.read_csv("knockout/r32_scorers.csv")
    os.makedirs("knockout/cards", exist_ok=True)
    for no in nums:
        m = pred[pred["match"] == int(no)]
        if not len(m):
            print(f"  match {no} not found"); continue
        m = m.iloc[0]
        svg = card(m, sc)
        out = f"knockout/cards/m{no}_card.png"
        cairosvg.svg2png(bytestring=svg.encode(), write_to=out, output_width=1200, output_height=1010)
        print(f"wrote {out}  ({m['home']} v {m['away']})")

if __name__ == "__main__":
    args = sys.argv[1:] or ["73"]
    main(args)
