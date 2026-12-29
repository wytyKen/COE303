"""Build the report from REPORT.md and the audited data on Windows.
Requires reportlab and the Microsoft YaHei regular and bold fonts.
"""
from pathlib import Path
import json
import os
import re

from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Drawing, Line, Rect, Circle, String
from reportlab.lib.colors import HexColor as color
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[2]
E = json.loads((ROOT/"analysis/evidence.json").read_text(encoding="utf8"))
PDF = ROOT/"output/pdf/COE303_FASA.pdf"
PDF.parent.mkdir(exist_ok=True, parents=True)
regular, bold = "MSYH", "MSYH-Bold"
for name, file in [(regular, "msyh.ttc"), (bold, "msyhbd.ttc")]:
    pdfmetrics.registerFont(TTFont(name, str(Path(os.getenv("WINDIR", "C:/Windows"))/"Fonts"/file)))
W,H=A4
X=46
T=W-2*X
navy=color("#112E43")
ink=color("#19364A")
teal=color("#006E67")
copper=color("#A74C2B")
slate=color("#4C6573")
pale=color("#E8F4F2")
rule=color("#C8D9DD")
fog=color("#F3F7F8")
white=color("#FFFFFF")


def label(d,x,y,text,size=9,fill=ink,font=regular,anchor="start"):
    d.add(String(x,y,text,fontName=font,fontSize=size,fillColor=fill,textAnchor=anchor))


def forest():
    d=Drawing(T,110)
    start=139
    pos=lambda v: start+(v+8)*22
    for value in range(-8,5,2):
        x=pos(value)
        d.add(Line(x,20,x,89,strokeWidth=1 if value==0 else .5,
                   strokeColor=slate if value==0 else rule))
        label(d,x,6,str(value),8,slate,anchor="middle")
    label(d,0,96,"候选减参照",8.5,slate)
    label(d,pos(0),96,"无差异",8.5,slate,anchor="middle")
    label(d,T-2,96,"差值与 95% 区间",8.5,slate,anchor="end")
    for i,(key,title) in enumerate([("A_vs_C","C 对 A   选择性更新"),("A_vs_B","B 对 A   两角色更新"),
                                     ("B_vs_C","C 对 B   两种更新")]):
        y=78-24*i
        m=E["prompts"]["clean"][key]
        a,b=m["ci95_pp"]
        point=m["delta_pp"]
        col=teal if i==0 else navy
        label(d,0,y-3,title,9.3,col,bold if i==0 else regular)
        d.add(Line(pos(a),y,pos(b),y,strokeColor=col,strokeWidth=1.65))
        for z in [pos(a),pos(b)]:
            d.add(Line(z,y-3,z,y+3,strokeColor=col,strokeWidth=1))
        d.add(Circle(pos(point),y,3.8,strokeColor=white,fillColor=col,strokeWidth=.7))
        label(d,T-2,y-3,f"{point:.2f}   [{a:.2f}, {b:.2f}]",9.4,col,bold if not i else regular,"end")
    return d


def batch():
    data=E["memory"]["replay"]["B_all_notes"][1]["batches"]
    d=Drawing(T,70)
    w=(T-5*5)/6
    for j,entry in enumerate(data):
        a=entry["active"]=="A_none"
        x=(w+5)*j
        d.add(Rect(x,3,w,64,strokeWidth=0,strokeColor=None,fillColor=fog if a else pale))
        d.add(Rect(x,64,w,3,strokeWidth=0,strokeColor=None,fillColor=slate if a else teal))
        label(d,x+w/2,48,f"第 {j+1} 批",8.4,slate,anchor="middle")
        label(d,x+w/2,29,"不注入" if a else "注入笔记",10,navy if a else teal,bold,"middle")
        label(d,x+w/2,12,f"{entry['hits']} / {entry['n']}",10,ink,regular,"middle")
    return d


def trial(name):
    return json.loads((ROOT / "results" / "review" / f"{name}_summary.json").read_text("utf8"))


def roles():
    stats = trial("matched")["scores"]["llm_log"]["by_role"]
    d = Drawing(T, 101)
    for j,(role,txt,tint) in enumerate([("solver","求解器先错",teal), ("editor","编辑器改错",copper)]):
        counts = stats[role]
        n = sum(counts.values())
        hit = counts[role]
        y = 70-j*30
        label(d, 0, y-3, txt, 10, ink, bold)
        x,w = 90,T-207
        d.add(Rect(x, y-7, w, 14, strokeColor=None, fillColor=fog))
        d.add(Rect(x, y-7, w*hit/n, 14, strokeColor=None, fillColor=tint))
        label(d, T-1,y-3, f"{hit}/{n}     {100*hit/n:.1f}%", 10, tint,bold,"end")
    for p in (0,.25,.50,.75,1.):
        x=90+(T-207)*p
        d.add(Line(x,24,x,88,strokeColor=rule,strokeWidth=.5))
        label(d,x,9,f"{100*p:.0f}%",8,slate,anchor="middle")
    return d


def online():
    batches=trial("stream")["batches"][1:]
    d = Drawing(T, 136)
    keys=["A","frozen","growing"]
    labels=["不注入","冻结初始笔记","逐批追加"]
    tints=[slate,navy,teal]
    for j, (name,tint) in enumerate(zip(labels,tints)):
        x=[116,202,318][j]
        d.add(Rect(x,119,9,9,fillColor=tint,strokeColor=None))
        label(d,x+14,119,name,9,tint)
    for k in (0,4,8):
        y=28+8*k
        d.add(Line(26,y,T-4,y,strokeColor=rule,strokeWidth=.55))
        label(d,14,y-3,str(k),8,slate,anchor="end")
    for j,b in enumerate(batches):
        mid=26+(j+.5)*(T-30)/5
        for i,(a,col) in enumerate(zip(keys,tints)):
            x=mid+(i-1)*19
            v=b["scores"][a]
            d.add(Rect(x-7,28,14,8*v,strokeColor=None,fillColor=col))
            label(d,x,31+8*v,str(v),8.6,col,bold,"middle")
        label(d,mid,10,f"第 {j+1} 批 / {b['notes_before']} 条",8.7,slate,anchor="middle")
    return d


def recoverability_fig():
    rec = trial("recoverability")["scores"]
    pol = rec["policies_on_matched"]
    nat = rec["policies_on_natural"]
    d = Drawing(T, 124)
    # Left panel: 144 dual-fault policies (rate out of 40% scale)
    label(d, 0, 112, "平衡双故障（144 条）等预算挽回率", 8.8, navy, bold)
    items = [
        ("固定修求解", pol["always_fix_solver"]["recovered"], 144, slate),
        ("ErrorProbe路由", pol["errorprobe_routed"]["recovered"], 144, copper),
        ("日志判官路由", pol["llm_log_routed"]["recovered"], 144, copper),
        ("固定修编辑", pol["always_fix_editor"]["recovered"], 144, navy),
        ("答案变化规则", pol["answer_changed_routed"]["recovered"], 144, teal),
    ]
    for i, (txt, hit, n, tint) in enumerate(items):
        y = 92 - i * 19
        label(d, 0, y - 3, txt, 8.2, ink, bold if i == 4 else regular)
        x, w = 78, 170
        d.add(Rect(x, y - 5, w, 10, strokeColor=None, fillColor=fog))
        bw = max(2.0, w * (hit / n) / 0.42)
        d.add(Rect(x, y - 5, bw, 10, strokeColor=None, fillColor=tint))
        label(d, x + w + 5, y - 3, f"{hit}/{n} ({100*hit/n:.1f}%)", 8.0, tint, bold if i >= 3 else regular)
    # Divider
    d.add(Line(318, 6, 318, 118, strokeColor=rule, strokeWidth=0.6))
    # Right panel: 52 natural stream failures
    label(d, 330, 112, "自然失败（52 条）挽回率", 8.8, navy, bold)
    n_items = [
        ("固定修求解", nat["always_fix_solver"], 52, navy),
        ("固定修编辑", nat["always_fix_editor"], 52, copper),
        ("答案变化规则", nat["answer_changed_routed"], 52, teal),
    ]
    for i, (txt, hit, n, tint) in enumerate(n_items):
        y = 84 - i * 24
        label(d, 330, y - 3, txt, 8.2, ink, bold if i == 2 else regular)
        x, w = 392, 68
        d.add(Rect(x, y - 5, w, 10, strokeColor=None, fillColor=fog))
        bw = max(1.5, w * (hit / n) / 0.16) if hit else 0
        if bw:
            d.add(Rect(x, y - 5, bw, 10, strokeColor=None, fillColor=tint))
        label(d, T - 1, y - 3, f"{hit}/52", 8.0, tint, bold, "end")
    label(d, 330, 14, "答案变化规则在两分布均达上限", 7.8, teal, bold)
    return d


figures={"paired":forest(),"replay":batch(),"roles":roles(),"online":online(),"recoverability":recoverability_fig()}
for key, drawing in figures.items():
    target=ROOT/f"analysis/{key}.svg"
    renderSVG.drawToFile(drawing,str(target))
    svg=target.read_text(encoding="utf-8")
    svg=svg.replace("MSYH-Bold","Microsoft YaHei; font-weight: bold").replace("MSYH","Microsoft YaHei")
    target.write_text(svg,encoding="utf-8")


def width(txt,f,s):
    return pdfmetrics.stringWidth(txt,f,s)


def wrap(txt,f,s,w):
    """Keep Roman words intact and closing punctuation with the preceding text."""
    lines=[]
    row=""
    for token in re.findall(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.\d+)?|[a-zA-Z0-9_./%+\-]+|.",txt):
        if row and width(row+token,f,s)>w:
            if token in '。？！、，）”》]）' or row.endswith(("（","“","[")):
                prev=row[-1]
                row=row[:-1]
                token=prev+token
            lines.append(row.strip())
            row=""
        row+=token
    if row.strip():
        lines.append(row.strip())
    return lines


def line(c,x,y,s,f,size,col,align="left"):
    c.setFillColor(col)
    c.setFont(f,size)
    {"left": c.drawString, "center":c.drawCentredString,"right":c.drawRightString}[align](x,y,s)


def block(c,x,y,txt,size=10.5,leading=18,w=T,font=regular,col=ink):
    rows=wrap(txt,font,size,w)
    for j,row in enumerate(rows):
        line(c,x,y-size-j*leading,row,font,size,col)
    return y-len(rows)*leading


def table(c,y,md,page,sz):
    cells=[list(map(str.strip,r.strip("|").split("|"))) for r in md.splitlines() if "---" not in r]
    ratios={1:[.285,.37,.345],2:[.25,.225,.205,.16,.16],4:[.28,.21,.245,.265],
            5:[.235,.125,.125,.17,.17,.175],6:[.24,.16,.15,.15,.15,.15],
            7:[.18,.13,.13,.18,.18,.2],8:[.216,.14,.155,.148,.148,.193],
            9:[.216,.14,.155,.148,.148,.193],10:[.25,.14,.12,.14,.16,.19],
            11:[.24,.16,.14,.14,.16,.16]}[page]
    fs=min(sz-.75,9.45)
    while any(width(v,bold if j==0 else regular,fs)>T*ratios[k]-12
              for j,row in enumerate(cells) for k,v in enumerate(row)):
        fs-=.1
    assert fs>=7.95, (page,fs)
    ht=sz*2.37
    for j,row in enumerate(cells):
        c.setFillColor(navy if j==0 else fog if j%2 else white)
        c.rect(X,y-ht,T,ht,fill=1,stroke=0)
        x=X
        for k,cell in enumerate(row):
            cw=T*ratios[k]
            left=(k==0 or page==1)
            line(c,x+7 if left else x+cw*.5,y-ht*.5-fs*.33,cell,bold if j==0 else regular,
                 fs,white if not j else ink,"left" if left else "center")
            x+=cw
        y-=ht
    c.setStrokeColor(rule)
    c.setLineWidth(.6)
    c.line(X,y,X+T,y)
    return y


def flow(c,p,section,size,space):
    y=H-68
    for i,txt in enumerate(section.split("\n\n")):
        if not i:
            if p==1:
                line(c,X,y-21,"面向持久化大语言模型多智能体系统的",bold,20,navy)
                line(c,X,y-58,"失败感知选择性适配",bold,28,teal)
                y-=67
            else:
                line(c,X,y-22,txt[3:],bold,21,navy)
                y-=39
        elif txt.startswith("### "):
            y-=space*.52
            line(c,X,y-13,txt[4:],bold,13.2,teal)
            y-=20
        elif txt.startswith("*Failure"):
            line(c,X,y-10,txt.strip("*"),regular,10.8,slate)
            y-=21
        elif txt.startswith("> "):
            rows=wrap(txt[2:],regular,size,T-31)
            ht=len(rows)*size*1.68+19
            c.setFillColor(pale)
            c.rect(X,y-ht,T,ht,stroke=0,fill=1)
            c.setFillColor(teal)
            c.rect(X,y-ht,2.5,ht,stroke=0,fill=1)
            block(c,X+15,y-10,txt[2:],size,size*1.68,T-31,regular,navy)
            y-=ht
        elif txt.startswith("|"):
            y=table(c,y,txt,p,size)
        elif txt.startswith("!["):
            title=txt[2:txt.index("](")]
            fig=figures[txt.split("/")[-1].split(".")[0]]
            y-=fig.height
            renderPDF.draw(fig,c,X,y)
            line(c,X,y-14,title,regular,8.7,slate)
            y-=19
        elif txt.startswith("["):
            part,url,year=re.match(r"(.+?)\]\((.+?)\)(.*)$",txt).groups()
            title=part.replace(". [",". ").replace(" ["," ")
            line(c,X,y-8,title+year,regular,8.55,teal)
            c.linkURL(url,(X,y-11,X+width(title+year,regular,8.55),y+1),relative=1,thickness=0)
            y-=12
            y+=space*.72
        else:
            if txt.startswith("**"):
                _,head,txt=txt.split("**")
                line(c,X,y-size,head,bold,size,navy)
                x=X+width(head,bold,size)
                lines=wrap(head+txt,regular,size,T-3)
                line(c,x,y-size,lines[0][len(head):],regular,size,ink)
                y-=size*1.68
                for row in lines[1:]:
                    line(c,X,y-size,row,regular,size,ink)
                    y-=size*1.68
            else:
                y=block(c,X,y,txt,size,size*1.68)
        y-=space
    return y+space


def main():
    sections=(ROOT/"REPORT.md").read_text(encoding="utf8").strip().split("\n\n---\n\n")
    names=["研究设计","原始归因","配对归因","选择性更新","持久化回放","同题对照","路由与修复","新题实测","记忆更新","归因改进与挽回","题型与案例","结论与复核"]
    assert len(sections)==len(names)
    c=canvas.Canvas(str(PDF),pagesize=A4,invariant=1)
    c.setTitle("面向持久化大语言模型多智能体系统的失败感知选择性适配")
    c.setAuthor("COE303")
    c.setSubject("Failure-Aware Selective Adaptation for Persistent LLM Multi-Agent Systems")
    for p,section in enumerate(sections,1):
        c.bookmarkPage(f"p{p}")
        c.addOutlineEntry(names[p-1],f"p{p}")
        line(c,X,H-35,"COE303",bold,10.2,teal)
        line(c,X+56,H-35,"本科科研课程报告",regular,9.4,slate)
        line(c,W-X,H-35,f"{p:02d}    /    {names[p-1]}",bold,9.4,slate,"right")
        c.setLineWidth(.65)
        c.setStrokeColor(rule)
        c.line(X,H-47,W-X,H-47)
        c.line(X,45,W-X,45)
        line(c,X,28,"FASA     /     机制级复现与配对实验",regular,8.6,slate)
        line(c,W-X-63,28,"2026.12.29",regular,8.6,slate,"right")
        line(c,W-X,28,f"{p}    /    {len(sections)}",bold,8.6,teal,"right")
        best=None
        for fs in [11,10.8,10.6,10.4,10.2,10,9.8,9.6,9.4]:
            minimal=flow(canvas.Canvas(None,pagesize=A4),p,section,fs,6)
            if minimal<62:
                continue
            step=(minimal-flow(canvas.Canvas(None,pagesize=A4),p,section,fs,7))
            gap=min(17,6+(minimal-65)/step)
            best=(fs,gap)
            break
        if not best:
            raise ValueError(f"Page {p} too long {minimal}")
        end=flow(c,p,section,*best)
        assert end>=59, (p,end)
        print(f"Page {p}: font {best[0]}, gap {best[1]:.1f}, bottom {end:.1f}")
        c.showPage()
    c.save()


if __name__=="__main__":
    main()
