"""Turn the images of kaggle/gg2_review into two folders of pages (Portuguese, open in any browser).

  1_leitura_cega/   for the pathologist: tissue only, no grade and no answer from Iris; the reading is
                    kept in the browser and saved as a CSV with one button
  2_respostas/      open AFTER the blind reading: reference grade, Iris's answers, attention, tiles

Usage:  python scripts/25_review_pages.py runs_kaggle/gg2_review/gg2_review --out runs/gg2_review
"""
import argparse
import shutil
from html import escape
from pathlib import Path

import pandas as pd

GG = ["benigno", "GG1", "GG2", "GG3", "GG4", "GG5"]
GROUP = {"lost": "perdida com a normalização", "gained": "ganha com a normalização", "kept": "sempre certa (controlo)"}
CSS = """
:root{color-scheme:light}*{box-sizing:border-box}
body{font:16px/1.5 system-ui,sans-serif;color:#191919;background:#fff;margin:0 auto;max-width:1180px;padding:24px}
h1{font-size:26px;line-height:1.25;margin:0 0 8px}h2{font-size:20px;margin:0 0 10px}p{max-width:75ch}
section{border-top:1px solid #d5d5d5;padding:24px 0;scroll-margin-top:60px}img{max-width:100%;display:block;height:auto}
.two{display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:28px;align-items:start}.two>a img{max-height:640px;width:auto}
@media(max-width:800px){.two{grid-template-columns:1fr}}
fieldset{border:0;padding:0;margin:0 0 16px}legend,.l{font-weight:600;padding:0;margin-bottom:4px;display:block}
label.o{display:inline-block;margin:0 14px 4px 0}input[type=radio]{width:17px;height:17px;vertical-align:-3px}
input[type=number],textarea{font:inherit;border:1px solid #888;border-radius:4px;padding:6px 8px}textarea{width:100%}
.bar{position:sticky;top:0;background:#fff;border-bottom:1px solid #d5d5d5;padding:10px 0;z-index:2;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
button{font:inherit;padding:7px 14px;border:1px solid #191919;background:#191919;color:#fff;border-radius:4px;cursor:pointer}
.row{display:flex;gap:16px;flex-wrap:wrap;margin:14px 0}figure{margin:0}figcaption{font-size:14px;color:#555;margin-bottom:4px}
.row img{max-height:430px}table{border-collapse:collapse;margin:8px 0}td,th{border-bottom:1px solid #d5d5d5;padding:4px 14px 4px 0;text-align:left}
"""
JS = """
const K='iris-gg2-leitura';let d={};try{d=JSON.parse(localStorage.getItem(K)||'{}')}catch(e){}
const F=[...document.querySelectorAll('form')];
function count(){n.textContent=F.filter(f=>(d[f.id]||{}).grau).length+' de '+F.length+' lâminas lidas'}
F.forEach(f=>{const v=d[f.id]||{};for(const k in v){const e=f.elements[k];if(e)e.value=v[k]}
 f.addEventListener('input',()=>{d[f.id]=Object.fromEntries(new FormData(f));try{localStorage.setItem(K,JSON.stringify(d))}catch(e){}count()});
 f.addEventListener('submit',e=>e.preventDefault())});count();
save.onclick=()=>{const c=['grau','padrao4','certeza','notas'],q=s=>'"'+String(s||'').replace(/"/g,'""')+'"';
 const t='lamina,'+c.join(',')+'\\n'+F.map(f=>[f.id,...c.map(k=>q((d[f.id]||{})[k]))].join(',')).join('\\n');
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+t],{type:'text/csv'}));a.download='leitura.csv';a.click()};
"""


def page(title, body, script=""):
    return (f'<!DOCTYPE html><html lang="pt-PT"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f"<title>{escape(title)}</title><style>{CSS}</style></head><body>{body}{f'<script>{script}</script>' if script else ''}</body></html>")


def blind_page(ids):
    radio = lambda name, opts: "".join(f'<label class="o"><input type="radio" name="{name}" value="{o}"> {o}</label>' for o in opts)
    out = [f"""<h1>Leitura de biópsias da próstata</h1>
<p>São {len(ids)} biópsias (H&amp;E) do conjunto público PANDA, por ordem aleatória. Pedimos o grau ISUP (Grade Group) de cada uma, sem
outra informação. A ordem é aleatória, por isso mesmo só as primeiras lâminas já são úteis.</p>
<p>Clique numa imagem para a abrir em tamanho grande (cerca de 10×). As respostas ficam guardadas neste navegador; no fim,
use o botão para gravar o ficheiro <b>leitura.csv</b>.</p>
<div class="bar"><span id="n"></span><button id="save" type="button">Gravar leitura.csv</button></div>"""]
    for s in ids:
        out.append(f"""<section><h2>{s}</h2><div class="two"><a href="{s}.jpg" target="_blank"><img src="{s}_small.jpg" alt="Biópsia {s}"></a>
<form id="{s}"><fieldset><legend>Grau</legend>{radio('grau', [*GG, 'não avaliável'])}</fieldset>
<label><span class="l">Padrão 4 no tumor (%), se possível</span><input type="number" name="padrao4" min="0" max="100"></label>
<fieldset style="margin-top:16px"><legend>Certeza</legend>{radio('certeza', ['alta', 'média', 'baixa'])}</fieldset>
<label><span class="l">Notas</span><textarea name="notas" rows="4"></textarea></label></form></div></section>""")
    return page("Leitura de biópsias da próstata", "".join(out), JS)


def key_page(d):
    out = [f"""<h1>Respostas: lâminas GG2 do Radboud e normalização de cor</h1>
<p><b>Abrir só depois da leitura cega.</b> A referência do PANDA é GG2 em todas as {len(d)} lâminas. Cada modelo foi treinado três vezes, e
nenhum viu a lâmina durante o treino.</p><p>Nos mapas, vermelho escuro marca as zonas a que o modelo deu mais atenção em
comparação com o resto da lâmina. O quadrado preto marca o tile visto pelo modelo.</p>"""]
    for s, r in d.iterrows():
        calls = lambda c: ", ".join(GG[r[f"{c}_{i}"]] for i in range(3))
        extra = ""
        if pd.notna(r.get("pattern4_of_cancer")):
            extra = f"<p>Na máscara do PANDA, o padrão 4 ocupa {100 * r.pattern4_of_cancer:.0f}% do tumor.</p>"
        fig = lambda f, c: f'<figure><figcaption>{c}</figcaption><img src="{f}" alt="{c}, {s}"></figure>'
        out.append(f"""<section><h2>{s}: {GROUP[r.group]}</h2><table><tr><th>Modelo</th><th>Três respostas</th><th>Probabilidade média de GG2</th></tr>
<tr><td>Cores originais</td><td>{calls('original')}</td><td>{100 * r.original_p2:.0f}%</td></tr>
<tr><td>Normalização de Macenko</td><td>{calls('macenko')}</td><td>{100 * r.macenko_p2:.0f}%</td></tr></table>{extra}
<div class="row">{fig(f'{s}_small.jpg', 'Original')}{fig(f'{s}_macenko.jpg', 'Normalizada')}{fig(f'{s}_attention_original.jpg', 'Atenção, original')}{fig(f'{s}_attention_macenko.jpg', 'Atenção, normalizada')}</div>
{fig(f'{s}_tiles_original.jpg', 'Tiles com mais atenção, original')}<br>{fig(f'{s}_tiles_macenko.jpg', 'Tiles com mais atenção, normalizada')}</section>""")
    return page("Respostas: GG2 e normalização", "".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    d = pd.read_csv(args.images / "all_gg2.csv").dropna(subset=["review_id"]).set_index("review_id").sort_index()
    ids = [s for s in d.index if (args.images / "blind" / f"{s}.jpg").exists()]
    blind, key = args.out / "1_leitura_cega", args.out / "2_respostas"
    shutil.copytree(args.images / "blind", blind, dirs_exist_ok=True)
    shutil.copytree(args.images / "key", key, dirs_exist_ok=True)
    for s in ids:
        shutil.copy(args.images / "blind" / f"{s}_small.jpg", key)
    (blind / "leitura.html").write_text(blind_page(ids))
    (key / "respostas.html").write_text(key_page(d.loc[ids]))
    d.loc[ids].to_csv(key / "respostas.csv")
    print(f"{len(ids)} slides -> {args.out}")


if __name__ == "__main__":
    main()
