"""Create a two-column scientific PDF matching the supplied paper's typography.

Uses the bundled ReportLab runtime; figures and statistics are generated separately.
"""
from pathlib import Path
import argparse
from collections import OrderedDict
import re
import json
import html
import hashlib
from reportlab.pdfgen import canvas
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
    Image, Table, TableStyle, KeepTogether, PageBreak, FrameBreak, NextPageTemplate)
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-dir',type=Path,default=ROOT/'output/paper')
parser.add_argument('--pdf',type=Path,default=ROOT/'output/pdf/NeuroRun_Research_Paper.pdf')
paper_args=parser.parse_args()
OUT=paper_args.source_dir.resolve()
PDF=paper_args.pdf.resolve()
SOURCE=OUT/'NeuroRun_Manuscript.md'
source=SOURCE.read_text(encoding='utf-8')
W,H=612,792
MARGIN=45
GAP=14
WIDTH=W-2*MARGIN
COL=(WIDTH-GAP)/2
TOP=748
BOTTOM=43

for name,path in [('TNR','times.ttf'),('TNR-Bold','timesbd.ttf'),('TNR-Italic','timesi.ttf'),('TNR-BoldItalic','timesbi.ttf')]:
    pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+path))
pdfmetrics.registerFontFamily('TNR',normal='TNR',bold='TNR-Bold',italic='TNR-Italic',boldItalic='TNR-BoldItalic')
styles={
 'body':ParagraphStyle('body',fontName='TNR',fontSize=10,leading=11.6,alignment=TA_JUSTIFY,
      firstLineIndent=10,spaceAfter=3.5,allowWidows=0,allowOrphans=0,splitLongWords=1),
 'abstract':ParagraphStyle('abstract',fontName='TNR-Bold',fontSize=9.5,leading=10.7,
      alignment=TA_JUSTIFY,spaceAfter=4,allowWidows=0,allowOrphans=0),
 'keywords':ParagraphStyle('keywords',fontName='TNR-Bold',fontSize=9.5,leading=10.7,spaceAfter=7),
 'section':ParagraphStyle('section',fontName='TNR',fontSize=10.2,leading=12,
      alignment=TA_CENTER,spaceBefore=8,spaceAfter=6,keepWithNext=True),
 'subsection':ParagraphStyle('subsection',fontName='TNR-Italic',fontSize=10,leading=11.6,
      spaceBefore=6,spaceAfter=4,keepWithNext=True),
 'caption':ParagraphStyle('caption',fontName='TNR',fontSize=8.4,leading=9.7,
      alignment=TA_JUSTIFY,spaceBefore=4,spaceAfter=9),
 'tabletitle':ParagraphStyle('tabletitle',fontName='TNR',fontSize=8.5,leading=10,
      alignment=TA_CENTER,spaceBefore=3,spaceAfter=5),
 'cell':ParagraphStyle('cell',fontName='TNR',fontSize=8.1,leading=9.3),
 'cellhead':ParagraphStyle('cellhead',fontName='TNR-Bold',fontSize=8.1,leading=9.3),
 'reference':ParagraphStyle('reference',fontName='TNR',fontSize=9.6,leading=11.6,
      alignment=TA_LEFT,leftIndent=19,firstLineIndent=-19,spaceAfter=7.5,splitLongWords=1),
}

def record(key,title,authors,year,venue,url,doi='',pages=''):
    return dict(key=key,title=title,authors=[{'literal':x} for x in authors],year=year,venue=venue,url=url,
                doi=doi,volume='',issue='',pages=pages,verified_via='primary publisher, repository, or author arXiv record')

refs={r['key']:r for r in json.loads((OUT/'verified_doi_references.json').read_text(encoding='utf-8'))}
additional=[
 record('dataset2a','BCI Competition 2008 - Graz data set A',['C. Brunner','R. Leeb','G. R. Muller-Putz','A. Schlogl','G. Pfurtscheller'],2008,'Dataset description','https://www.bbci.de/competition/iv/desc_2a.pdf'),
 record('physiodata','EEG Motor Movement/Imagery Dataset, version 1.0.0',['G. Schalk'],2009,'PhysioNet','https://physionet.org/content/eegmmidb/1.0.0/','10.13026/C28G6P'),
 record('eegtcnet','EEG-TCNet: An Accurate Temporal Convolutional Network for Embedded Motor-Imagery Brain-Machine Interfaces',['T. M. Ingolfsson','M. Hersche','X. Wang','N. Kobayashi','L. Cavigelli','L. Benini'],2020,'arXiv:2006.00622','https://arxiv.org/abs/2006.00622'),
 record('fbcnet','FBCNet: A Multi-view Convolutional Neural Network for Brain-Computer Interface',['R. Mane','E. Chew','K. Chua','K. K. Ang','N. Robinson','A. P. Vinod','S.-W. Lee','C. Guan'],2021,'arXiv:2104.01233','https://arxiv.org/abs/2104.01233'),
 record('atcrepo','EEG-ATCNet: official TensorFlow implementation and published checkpoints',['H. Altaheri'],2026,'GitHub, commit 65162fb359ea46a2f62c885a9987247ab491ee7a; accessed Oct. 11, 2026','https://github.com/Altaheri/EEG-ATCNet/tree/65162fb359ea46a2f62c885a9987247ab491ee7a'),
 record('attention','Attention Is All You Need',['A. Vaswani','N. Shazeer','N. Parmar','J. Uszkoreit','L. Jones','A. N. Gomez','L. Kaiser','I. Polosukhin'],2017,'Advances in Neural Information Processing Systems 30; arXiv:1706.03762','https://arxiv.org/abs/1706.03762'),
 record('tcn','An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling',['S. Bai','J. Z. Kolter','V. Koltun'],2018,'arXiv:1803.01271','https://arxiv.org/abs/1803.01271'),
 record('adam','Adam: A Method for Stochastic Optimization',['D. P. Kingma','J. Ba'],2015,'International Conference on Learning Representations; arXiv:1412.6980','https://arxiv.org/abs/1412.6980'),
 record('batchnorm','Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift',['S. Ioffe','C. Szegedy'],2015,'International Conference on Machine Learning; arXiv:1502.03167','https://arxiv.org/abs/1502.03167'),
 record('dropout','Dropout: A Simple Way to Prevent Neural Networks from Overfitting',['N. Srivastava','G. Hinton','A. Krizhevsky','I. Sutskever','R. Salakhutdinov'],2014,'Journal of Machine Learning Research, vol. 15','https://jmlr.org/papers/v15/srivastava14a.html',pages='1929-1958'),
 record('tensorflow','TensorFlow: Large-Scale Machine Learning on Heterogeneous Distributed Systems',['M. Abadi et al.'],2016,'arXiv:1603.04467','https://arxiv.org/abs/1603.04467'),
 record('sklearn','Scikit-learn: Machine Learning in Python',['F. Pedregosa et al.'],2011,'Journal of Machine Learning Research, vol. 12','https://jmlr.org/papers/v12/pedregosa11a.html',pages='2825-2830'),
 record('calibration','On Calibration of Modern Neural Networks',['C. Guo','G. Pleiss','Y. Sun','K. Q. Weinberger'],2017,'Proceedings of Machine Learning Research, vol. 70','https://arxiv.org/abs/1706.04599',pages='1321-1330'),
]
refs.update({r['key']:r for r in additional})
refs['mne']['authors']=[{'literal':n} for n in ['A. Gramfort','M. Luessi','E. Larson','D. A. Engemann','D. Strohmeier','C. Brodbeck','R. Goj','M. Jas','T. Brooks','L. Parkkonen','M. Hamalainen']]
refs['mne']['verified_via']='Crossref metadata plus full author list checked on the primary Frontiers article'
order=[]
for group in re.findall(r'\[@([^\]]+)\]',source):
    for key in re.split(r';\s*@?',group):
        key=key.strip()
        if key not in refs:raise ValueError('Unknown citation: '+key)
        if key not in order:order.append(key)
numbers={k:i+1 for i,k in enumerate(order)}
if len(order)<30:raise ValueError('At least 30 cited references required')
figure_order=[m.group(1) for m in re.finditer(r'^:::?(?:widefigure|figure)\s+(\S+)',source,re.M)]
figure_order=re.findall(r'^:::(?:widefigure|figure)\s+(\S+)',source,re.M)
figure_numbers={k:i+1 for i,k in enumerate(figure_order)}

def clean(t):
    return html.unescape(t).replace('\u2013','-').replace('\u2014','-').replace('\u2011','-').replace('\u2212','-')

def rich(text):
    text=html.escape(clean(text))
    def cite(m):
        ks=[k.strip() for k in re.split(r';\s*@?',m.group(1))]
        return ', '.join(f'<link href="#ref{numbers[k]}" color="#163d63">[{numbers[k]}]</link>' for k in ks)
    text=re.sub(r'\[@([^\]]+)\]',cite,text)
    text=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',text)
    return text

def p(text,kind='body'):
    result=Paragraph(rich(text),styles[kind]);result.paper_kind=kind;return result

def image_flow(path,width=COL,max_height=300):
    with PILImage.open(path) as img:iw,ih=img.size
    scale=min(width/iw,max_height/ih)
    return Image(str(path),width=iw*scale,height=ih*scale,hAlign='CENTER')

figure_manifest=[]
table_count=0
def make_figure(key,caption,wide=False):
    path=OUT/'figures'/f'{key}.png'
    if not path.exists():raise ValueError('Missing figure '+str(path))
    number=figure_numbers[key]
    figure_manifest.append({'number':number,'key':key,'caption':caption,'wide':wide})
    width=WIDTH if wide else COL
    im=image_flow(path,width,max_height=350 if wide else 275)
    return [im,p(f'Fig. {number}. '+caption,'caption')]

def make_table(title,rows):
    global table_count
    table_count+=1
    n=len(rows[0]); width=COL
    if n==2: widths=[width*.46,width*.54]
    elif n==3:widths=[width*.29,width*.39,width*.32]
    elif n==4:widths=[width*.32,width*.18,width*.23,width*.27]
    elif n==5:widths=[width*.31]+[width*.1725]*4
    else:widths=[width/n]*n
    items=[[Paragraph(rich(c),styles['cellhead' if i==0 else 'cell']) for c in row] for i,row in enumerate(rows)]
    tbl=Table(items,colWidths=widths,hAlign='CENTER',repeatRows=1)
    tbl.setStyle(TableStyle([
      ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),3),
      ('RIGHTPADDING',(0,0),(-1,-1),3),('TOPPADDING',(0,0),(-1,-1),4),
      ('BOTTOMPADDING',(0,0),(-1,-1),4),
      ('LINEABOVE',(0,0),(-1,0),.7,colors.black),('LINEBELOW',(0,0),(-1,0),.45,colors.black),
      ('LINEBELOW',(0,-1),(-1,-1),.65,colors.black),
      ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f4f6f8')])]))
    return KeepTogether([p('TABLE '+str(table_count)+'. '+title.upper(),'tabletitle'),tbl,Spacer(1,9)])

class HeadingTogether(KeepTogether):
    """Keep headings with at least three lines, not an entire long paragraph."""
    def split(self,aW,aH):
        content=self._content
        if len(content)>1 and getattr(content[-1],'paper_kind',None)=='body' and all(
            getattr(item,'paper_kind',None) in ('section','subsection') for item in content[:-1]):
            minimum=0
            for item in content[:-1]:
                _,height=item.wrapOn(self.canv,aW,aH)
                minimum+=height+item.getSpaceBefore()+item.getSpaceAfter()
            body=content[-1]
            _,height=body.wrapOn(self.canv,aW,aH)
            minimum+=min(height,3*body.style.leading)
            if aH>=minimum:
                return content[:]
        return super().split(aW,aH)


class PaperDoc(BaseDocTemplate):
    keepTogetherClass=HeadingTogether
    def handle_flowable(self, flowables):
        # Let nearby prose occupy a column while a complete scientific figure or
        # table waits for space. Preserve figure/table order and section boundaries.
        if flowables and hasattr(self, 'frame'):
            item=flowables[0]
            if getattr(item,'paper_float',False) and not self.frame._atTop:
                remaining=self.frame._y-self.frame._y1p
                item.wrapOn(self.canv,self.frame._aW,remaining)
                if item._H > remaining and remaining > 24 and len(flowables)>1:
                    index=1
                    while index<len(flowables) and getattr(flowables[index],'paper_float',False):
                        index+=1
                    if index==len(flowables):
                        return super().handle_flowable(flowables)
                    following=flowables[index]
                    kind=getattr(following,'paper_kind',None)
                    if kind=='body' or isinstance(following,Spacer) or getattr(following,'paper_equation',False):
                        flowables.insert(0,flowables.pop(index))
                    elif kind in ('section','subsection'):
                        end=index
                        while end<len(flowables) and getattr(flowables[end],'paper_kind',None) in ('section','subsection'):
                            end+=1
                        if end<len(flowables) and getattr(flowables[end],'paper_kind',None)=='body':
                            prose=flowables[index:end+1]
                            del flowables[index:end+1]
                            flowables[0:0]=prose
        return super().handle_flowable(flowables)

    def afterFlowable(self,flowable):
        if getattr(flowable,'paper_kind',None)=='section':
            text=flowable.getPlainText();key='sec'+str(self.seq.nextf('section'))
            self.canv.bookmarkPage(key);self.canv.addOutlineEntry(text,key,level=0,closed=False)

title=source.splitlines()[0][2:]
authors=re.search(r'^Authors:\s*(.+)$',source,re.M).group(1).replace(';',',')
title_style=ParagraphStyle('title',fontName='TNR',fontSize=21.5,leading=23.8,alignment=TA_CENTER)
title_para=Paragraph(html.escape(title),title_style)
tw,th=title_para.wrap(WIDTH,150)
title_y=H-48-th
author_y=title_y-22
affiliation_y=author_y-16
first_top=affiliation_y-44

def page_common(c,doc):
    c.saveState();c.setFont('TNR',8);c.setFillColor(colors.HexColor('#555555'))
    c.drawCentredString(W/2,25,str(doc.page));c.restoreState()

def first_page(c,doc):
    page_common(c,doc)
    c.saveState();title_para.drawOn(c,MARGIN,title_y)
    c.setFillColor(colors.black);c.setFont('TNR',11.5);c.drawCentredString(W/2,author_y,authors)
    c.setFont('TNR',10.3)
    for i,text in enumerate(['Department of Biomedical Engineering','Higher Technological Institute','Cairo, Egypt']):
        c.drawCentredString(W/2,affiliation_y-12*i,text)
    c.restoreState()

def frame(name,x,y,w,h):return Frame(x,y,w,h,id=name,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
normal=[frame('left',MARGIN,BOTTOM,COL,TOP-BOTTOM),frame('right',MARGIN+COL+GAP,BOTTOM,COL,TOP-BOTTOM)]
first=[frame('first-left',MARGIN,BOTTOM,COL,first_top-BOTTOM),frame('first-right',MARGIN+COL+GAP,BOTTOM,COL,first_top-BOTTOM)]
wide_h=395
wide=[frame('wide',MARGIN,TOP-wide_h,WIDTH,wide_h),
      frame('wide-left',MARGIN,BOTTOM,COL,TOP-wide_h-BOTTOM-6),
      frame('wide-right',MARGIN+COL+GAP,BOTTOM,COL,TOP-wide_h-BOTTOM-6)]
doc=PaperDoc(str(PDF),pagesize=(W,H),leftMargin=MARGIN,rightMargin=MARGIN,
            topMargin=44,bottomMargin=BOTTOM,title=title,author=authors,
            subject=('Four-class MI-EEG: temporal attention and pooled participant adaptation'
                     if (OUT/'revision_evidence.json').exists() else
                     'Four-class MI-EEG: ATCNet reproduction and from-scratch wavelet-CNN ablation'),
            pageCompression=1,allowSplitting=1,keepTogetherClass=HeadingTogether)
doc.addPageTemplates([PageTemplate('first',first,onPage=first_page,autoNextPageTemplate='normal'),
                     PageTemplate('normal',normal,onPage=page_common),
                     PageTemplate('wide',wide,onPage=page_common,autoNextPageTemplate='normal')])

def author_string(record):
    result=[]
    for a in record['authors']:
        if 'literal' in a:result.append(a['literal']);continue
        initials=' '.join(w[0]+'.' for w in re.split(r'[\s-]+',a.get('given','')) if w)
        result.append((initials+' '+a.get('family','')).strip())
    if len(result)>6:return ', '.join(result[:3])+' et al.'
    return ', '.join(result)

def reference_paragraph(key):
    r=refs[key];num=numbers[key];author=author_string(r)
    venue=r['venue']
    if r.get('volume'):venue+=', vol. '+r['volume']
    if r.get('issue'):venue+=', no. '+r['issue']
    if r.get('pages'):venue+=', pp. '+str(r['pages'])
    label='doi: '+r['doi'] if r.get('doi') else r['url'].replace('https://','')
    if key=='atcrepo':label='Pinned source and checkpoints'
    text=(f'<a name="ref{num}"/>[{num}] {html.escape(clean(author))}, '
          f'&quot;{html.escape(clean(r["title"]))},&quot; <i>{html.escape(clean(venue))}</i>, '
          f'{r["year"]}. <link href="{html.escape(r["url"],quote=True)}" color="#163d63">{html.escape(label)}</link>.')
    return Paragraph(text,styles['reference'])

blocks=re.split(r'\n\s*\n',source.strip())
story=[];next_kind='body';equation_count=0
for block in blocks:
    block=block.strip()
    if block.startswith(':::abstract\n'):
        story.append(p('Abstract - '+' '.join(block.splitlines()[1:]),'abstract'));continue
    if block.startswith(':::keywords\n'):
        story.append(p('Index Terms - '+' '.join(block.splitlines()[1:]),'keywords'));continue
    if block.startswith('# ') or block.startswith('Authors:') or block.startswith('Affiliation:'):continue
    if block==':::abstract':next_kind='abstract';continue
    if block==':::keywords':next_kind='keywords';continue
    if block.startswith('## '):story.append(p(block[3:],'section'));continue
    if block.startswith('### '):story.append(p(block[4:],'subsection'));continue
    if block.startswith(':::widefigure '):
        key,caption=block[len(':::widefigure '):].split(' | ',1)
        story.extend([NextPageTemplate('wide'),PageBreak(),NextPageTemplate('normal')])
        story.extend(make_figure(key,caption,wide=True));story.append(FrameBreak());continue
    if block.startswith(':::figure '):
        key,caption=block[len(':::figure '):].split(' | ',1)
        group=KeepTogether(make_figure(key,caption));group.paper_float=True
        story.append(group);continue
    if block.startswith(':::table '):
        lines=block.splitlines();title_table=lines[0][len(':::table '):]
        rows=[[v.strip() for v in line.strip('|').split('|')] for line in lines[1:] if not re.match(r'^\|[\s|:-]+\|$',line)]
        if not rows:raise ValueError('Empty table '+title_table)
        group=make_table(title_table,rows);group.paper_float=True
        story.append(group);continue
    if block==':::subjecttable':
        stats=json.loads((OUT/'scientific_statistics.json').read_text())
        rows=[['ID','T val.','Fusion','Temp.','DWT','ATCNet']]
        for row in stats['per_subject']:
            rows.append([f'A{row["subject"]:02d}']+[f'{row[v]*100:.2f}' for v in ['validation','fusion','temporal','wavelet','atcnet']])
        story.append(make_table('Participant balanced accuracy (%); E unless labeled T validation',rows));continue
    if block.startswith(':::equation '):
        equation_count+=1
        equation_path=OUT/'equations'/f'eq-{equation_count:02d}.png'
        with PILImage.open(equation_path) as eqimg: ew,eh=eqimg.size
        escale=min(72/350,(COL-27)/ew,35/eh)
        im=Image(str(equation_path),width=ew*escale,height=eh*escale,hAlign='CENTER')
        eq=Table([[im,Paragraph(f'({equation_count})',styles['cell'])]],colWidths=[COL-23,23],hAlign='CENTER')
        eq.paper_equation=True
        eq.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0)]))
        story.extend([Spacer(1,3),eq,Spacer(1,5)]);continue
    if block==':::references':
        story.append(p('REFERENCES','section'))
        story.extend(reference_paragraph(key) for key in order);continue
    if block.startswith(':::'):raise ValueError('Unknown directive '+block[:50])
    text=' '.join(block.splitlines())
    if next_kind=='abstract':text='Abstract - '+text
    if next_kind=='keywords':text='Index Terms - '+text
    story.append(p(text,next_kind));next_kind='body'

PDF.parent.mkdir(parents=True,exist_ok=True)
doc.build(story)
reader=PdfReader(PDF)
text='\n'.join(page.extract_text() or '' for page in reader.pages)
assert len(reader.pages)>=10, f'Only {len(reader.pages)} pages'
assert len(figure_manifest)==len(figure_order) and len(figure_manifest)>=27
assert all(name in text for name in ['Mohamed Aouf','Nadia','Moaaz Yasser','Eslam Mohamed'])
assert all(value in text for value in ['81.10%','56.52%','57.25%','52.43%'])
assert not re.search(r'\[@|:::|TODO|TBD',text)
assert 'screenshot' not in text.lower()
for num in range(1,len(order)+1):assert f'[{num}]' in text

ordered=[dict(refs[key],number=numbers[key]) for key in order]
(OUT/'references.json').write_text(json.dumps(ordered,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'figure_captions.json').write_text(json.dumps(figure_manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'NeuroRun_Research_Paper.txt').write_text(text,encoding='utf-8')
bib=[]
for r in ordered:
    bib.append('@misc{'+r['key']+',\n  title = {'+clean(r['title'])+'},\n  author = {'+' and '.join(a.get('literal',(a.get('given','')+' '+a.get('family','')).strip()) for a in r['authors'])+'},\n  year = {'+str(r['year'])+'},\n  howpublished = {'+clean(r['venue'])+'},\n  url = {'+r['url']+'}'+(',\n  doi = {'+r['doi']+'}' if r.get('doi') else '')+'\n}')
(OUT/'references.bib').write_text('\n\n'.join(bib)+'\n',encoding='utf-8')
manifest={'pdf':str(PDF),'pages':len(reader.pages),'figures':len(figure_manifest),'tables':table_count,
          'equations':equation_count,'cited_references':len(order),'text_words':len(text.split()),
          'page_text_words':[len((p.extract_text() or '').split()) for p in reader.pages],
          'sha256':hashlib.sha256(PDF.read_bytes()).hexdigest(),'visual_review':'pending',
          'template':'US Letter; Times New Roman; two columns; supplied institutional affiliation',
          'frontend_images':0,'authors':authors,
          'measured_results_source':('artifacts/experiments/neurocross_mi/run_v1/evaluation.json'
                                     if (OUT/'revision_evidence.json').exists() else
                                     'artifacts/models/fusion_v2/bnci_fusion_evaluation.json'),
          'historical_results_source':'artifacts/models/fusion_v2/bnci_fusion_evaluation.json',
          'atcnet_origin':'official published checkpoints; not locally retrained'}
(OUT/'paper_validation.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(manifest,indent=2))
