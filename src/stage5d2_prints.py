"""Owned printable layouts for real-photo acquisition, not synthetic photo substitutes."""
from __future__ import annotations
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from src.stage5d1_pilot import specifications
from src.stage5d1_selection import ROOT,MANIFEST,FONT_ORDER,read_csv,stable_write
from src.stage5d2_diagnostics import h,json_bytes

OUT=ROOT/'artifacts/stage5d2-print-pack-v1'
STYLES=(('canonical',3,9,9,84),('editorial',2,7,6,80),('magazine',3,6,12,76))

def draw_page(row,font_id):
    capture=row['real_capture_id'];index=int(capture[1:])-1;style,thin,thick,border,size=STYLES[index//2]
    specs,dirs=specifications();spec=specs[font_id]
    font=ImageFont.truetype(str(dirs[font_id]/spec.filename),size*2)
    if spec.axes:font.set_variation_by_axes([v for _,v in spec.axes])
    image=Image.new('RGB',(3200,3600),'white');draw=ImageDraw.Draw(image)
    left,top,right,bottom=250,450,2950,3150
    def rectangle(x0,y0,x1,y1):draw.rectangle((x0,y0,x1-1,y1-1),fill=(0,0,0))
    for offset in range(1,9):
        w=thick if offset in (3,6) else thin;x=left+300*offset;y=top+300*offset
        rectangle(x-w,top,x+w,bottom);rectangle(left,y-w,right,y+w)
    for x0,x1 in ((left,left+2*border),(right-2*border,right)):rectangle(x0,top,x1,bottom)
    for y0,y1 in ((top,top+2*border),(bottom-2*border,bottom)):rectangle(left,y0,right,y1)
    minimum=999;clues=[]
    for i,ch in enumerate(row['puzzle']):
        rr,cc=divmod(i,9);clues.append(int(ch))
        if ch=='0':continue
        box=draw.textbbox((0,0),ch,font=font);x=left+cc*300+150-(box[0]+box[2])/2;y=top+rr*300+150-(box[1]+box[3])/2
        minimum=min(minimum,(300-(box[2]-box[0]))/4,(300-(box[3]-box[1]))/4)
        draw.text((x,y),ch,font=font,fill=(0,0,0))
    if minimum<12:raise ValueError('Print glyph too close to cell boundary')
    image=image.resize((1600,1800),Image.Resampling.LANCZOS);caption=ImageDraw.Draw(image)
    caption_font=ImageFont.truetype(str(dirs['roboto']/specs['roboto'].filename),30)
    caption.text((125,120),f'{capture} | {font_id} | {style} | {row["puzzle_id"][:12]}',font=caption_font,fill='black')
    caption.text((125,1630),'Take diffuse / oblique / challenging photos. Keep all corners visible.',font=caption_font,fill='black')
    metadata={'schema_name':'stage5d-print-reference','schema_version':1,'capture_id':capture,'puzzle_id':row['puzzle_id'],'puzzle':row['puzzle'],'labels_row_major':clues,'font_id':font_id,'font_sha256':spec.sha256,'font_size_print_px':size,'style':style,'thin_px':thin,'separator_px':thick,'border_px':border,'page_px':[1600,1800],'dpi':300,'board_quad_print_edge_px':[[125,225],[1475,225],[1475,1575],[125,1575]],'minimum_glyph_cell_clearance_px':minimum,'selection_sha256':h(MANIFEST),'meaning':'Print acquisition asset only. Not a real camera photo, not a diagnostic model input; photo corners must be manually annotated in the photograph display frame.'}
    return image,metadata

def run():
    import io
    rows=sorted([r for r in read_csv(MANIFEST) if r['role']=='real-development-pilot'],key=lambda r:r['real_capture_id'])
    if len(rows)!=6:raise ValueError('Six capture groups required')
    templates=[];pages=[]
    for row,font in zip(rows,FONT_ORDER):
        image,a=draw_page(row,font);stream=io.BytesIO();image.save(stream,format='PNG',dpi=(300,300),optimize=False,compress_level=9)
        path=OUT/f'{row["real_capture_id"]}.png';stable_write(path,stream.getvalue());a['image_sha256']=h(path)
        stable_write(OUT/f'{row["real_capture_id"]}.json',json_bytes(a));pages.append(a)
        for condition in ('diffuse','oblique','challenging'):
            templates.append({'schema_name':'stage5d-real-reference','schema_version':1,'capture_id':row['real_capture_id'],'puzzle_id':row['puzzle_id'],'planned_font_id':font,'condition':condition,'role':'development','planned_filename':f'{row["real_capture_id"]}_{condition}.jpg','puzzle_expected_from_manifest':row['puzzle'],'puzzle_visible_verified':None,'image_sha256':None,'raw_dimensions':None,'display_dimensions':None,'raw_exif_orientation':None,'orientation_policy':'EXIF-display-oriented','board_corners_edge_xy':None,'layout':a['style'],'session_id':None,'camera':None,'rights_notes':None,'review_pass_1':None,'review_pass_2':None,'adjudication':None})
    html='<!doctype html><html lang="en"><meta charset="utf-8"><title>Stage 5D real-photo print pack</title><style>@page{size:A4 portrait;margin:1cm}body{margin:0;font-family:sans-serif}section{break-after:page;page-break-after:always}section:last-child{break-after:auto}img{width:13.5467cm;height:15.24cm;display:block;margin:auto}p{text-align:center;font-size:10pt}</style><body>'
    for a in pages:html+=f'<section><p>{a["capture_id"]}: A4 portrait, scale 100%, disable browser headers/footers. Photograph the physical paper.</p><img src="{a["capture_id"]}.png" alt="{a["capture_id"]} print layout"></section>'
    html+='</body></html>'
    stable_write(OUT/'print-all.html',html.encode());stable_write(OUT/'photo-reference-template.json',json_bytes(templates))
    stable_write(OUT/'print-manifest.json',json_bytes({'pages':pages,'planned_photos':18,'actual_camera_photos':0,'no_solutions_in_pages':True,'code_sha256':h(Path(__file__))}))
    overview=Image.new('RGB',(6*250,300),'white')
    for i,row in enumerate(rows):
        with Image.open(OUT/f'{row["real_capture_id"]}.png') as im:overview.paste(im.resize((240,270),Image.Resampling.LANCZOS),(i*250,0))
    overview.save(OUT/'print-contact-sheet.png')
    print('Six 300-DPI print PNGs, reference sidecars, A4 print-all.html and 18 empty photo-reference slots. These are not photographs.')

if __name__=='__main__':run()
