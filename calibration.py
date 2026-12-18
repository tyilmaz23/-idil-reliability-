"""Generate Figure 6 and its plotted data from the matched calibration table."""
import argparse,csv,math
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor,white
R=Path(__file__).resolve().parent
colors=['#006198','#BD480B','#007869']
ink='#172F43'
def draw(source,out):
    out.mkdir(exist_ok=True,parents=True)
    with source.open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if (r['grid'],r['group'],r['horizon'],r['panel'])==('Q3_spread00','fleet','30','matched') and r['condition'] in ('clean','h24')]
    if not rows:raise ValueError('Missing Q3 bins')
    with (out/'figure6.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    c=Canvas(str(out/'figure6.pdf'),pagesize=(512,495),invariant=1)
    c.setAuthor('');c.setTitle('');c.setCreator('ReportLab')
    def txt(x,y,t,size=10,bold=False,align='center'):
        c.setFillColor(HexColor(ink));c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
        {'center':c.drawCentredString,'right':c.drawRightString,'left':c.drawString}[align](x,y,str(t))
    def point(x,y,j,open_symbol):
        color=HexColor(colors[j]);c.setFillColor(white if open_symbol else color)
        c.setLineWidth(1.1 if open_symbol else .5);c.setStrokeColor(color if open_symbol else white)
        if j==0:c.circle(x,y,3.05,fill=1)
        elif j==1:c.rect(x-2.85,y-2.85,5.7,5.7,fill=1)
        else:
            path=c.beginPath();path.moveTo(x,y+3.95);path.lineTo(x-3.65,y-2.6);path.lineTo(x+3.65,y-2.6);path.close()
            c.drawPath(path,fill=1)
    side=194
    def scale(p):return side*math.log1p(1000*p)/math.log1p(1000)
    ticks=[0,.1,.5,2,10,30,100]
    for i,(model,cond) in enumerate([('idil','clean'),('gru','clean'),('idil','h24'),('gru','h24')]):
        x=57+(i%2)*242;y=267-(i//2)*223
        txt(x-30,y+side+4,'ABCD'[i],12,True)
        for t in ticks:
            d=scale(t/100)
            c.setStrokeColor(HexColor('#DAE3E9'));c.setLineWidth(.47)
            c.line(x+d,y,x+d,y+side);c.line(x,y+d,x+side,y+d)
            txt(x-7,y+d-3,t,9,align='right');txt(x+d,y-14,t,9)
        c.setStrokeColor(HexColor('#54697A'));c.setLineWidth(.75)
        c.line(x,y,x+side,y);c.line(x,y,x,y+side)
        c.setDash(3,2);c.line(x,y,x+side,y+side);c.setDash()
        for j,seed in enumerate(['13','43','44']):
            sub=[r for r in rows if (r['model'],r['seed'],r['condition'])==(model,seed,cond)]
            if not sub:raise ValueError('Incomplete panel')
            for r in sub:
                if int(r['known'])==0:continue
                xx,yy=[scale(float(r[field])) for field in ['predicted','observed']]
                point(x+xx,y+yy,j,int(r['known'])<30)
    txt(270,8,'Mean predicted 30-day failure probability (%)',11,True)
    c.saveState();c.translate(12,252);c.rotate(90);txt(0,0,'Observed 30-day failure frequency (%)',11,True);c.restoreState()
    for j,seed in enumerate([13,43,44]):
        xx=52+83*j;point(xx,483,j,False);txt(xx+9,480,'Seed '+str(seed),10,align='left')
    point(311,483,0,True);txt(321,480,'Fewer than 30 known outcomes',10,align='left')
    c.showPage();c.save()
    print('Nonempty bins:',len(rows),'Plotted:',sum(int(r['known'])>0 for r in rows))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=R/'reference/quarterly/calibration.csv')
    parser.add_argument('--out',type=Path,default=R/'work/plot')
    args=parser.parse_args()
    draw(args.input,args.out)
