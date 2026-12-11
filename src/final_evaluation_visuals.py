"""Post-completion held-out evidence sheets only. No Detector/OCR/Solver calls."""
from io import BytesIO
import math
import numpy as np
import cv2
from PIL import Image,ImageDraw

def create_sheets(plan,cohort):
    from src import final_evaluation as f,versioned_json as j
    from src.input_compatibility import prepare_image
    from src.grid_detection import decode_image
    from src.geometry import edge_to_opencv_homography
    rows=[r for r in plan['rows'] if r['cohort']==cohort];selected={}
    if cohort=='icosys-test':selected={r['key']:r for r in rows}
    else:
        for r in rows:selected.setdefault((r['font'],r['variant']),r)
        selected={r['key']:r for r in selected.values()}
        for wanted in (True,False):
            found=0
            for r in rows:
                score=j.read(f.OUT/'cases'/cohort/r['key']/'score.json')
                if score['branches']['automatic']['exact_board']==wanted:
                    selected[r['key']]=r;found+=1
                    if found==6:break
    thumbnails=[]
    for row in sorted(selected.values(),key=lambda r:r['key']):
        folder=f.OUT/'cases'/cohort/row['key'];score=j.read(folder/'score.json');auto=j.read(folder/'automatic.json')['response']
        rgb,_=decode_image(prepare_image(f.local(row['image']).read_bytes())[0]);_,corners,_=f.read_reference(row)
        original=Image.fromarray(rgb);draw=ImageDraw.Draw(original)
        def polygon(q,color):draw.line([tuple(v) for v in q]+[tuple(q[0])],fill=color,width=max(2,round(max(original.size)/400)))
        polygon(corners,'#00a050');q=auto.get('detection',{}).get('board_corners_edge_xy')
        if q is not None:polygon(q,'#ff4400')
        original.thumbnail((420,420));sheet=Image.new('RGB',(1260,510),'#f4f1e9');d=ImageDraw.Draw(sheet)
        title=f'{row["key"][:45]} | status:{score["detector_status"]} | exact:{score["branches"]["automatic"]["exact_board"]}'
        d.text((8,8),title,fill='black');d.text((8,26),'Reference outline green; automatic orange | Actual rectified pixels | Automatic42x42crop mosaic',fill='black')
        sheet.paste(original,(6,55))
        if q is not None:
            h=cv2.getPerspectiveTransform(np.array(q,np.float32),np.array([[0,0],[450,0],[450,450],[0,450]],np.float32))
            view=cv2.warpPerspective(rgb,edge_to_opencv_homography(h),(450,450),borderValue=(255,255,255))
            sheet.paste(Image.fromarray(view).resize((420,420)),(426,55))
        else:d.text((440,80),'No automatic board extraction; failure retained.',fill='black')
        if (folder/'automatic.npy').exists():
            x=np.load(folder/'automatic.npy',allow_pickle=False);mosaic=x.reshape(9,9,42,42).transpose(0,2,1,3).reshape(378,378)
            sheet.paste(Image.fromarray(mosaic).convert('RGB'),(866,55))
        d.text((8,485),'Post-hoc reporting only; not tuning. iCoSys outline geometry is approximate. No human confirmation simulated.',fill='black')
        stream=BytesIO();sheet.save(stream,format='PNG');f.put(f.OUT/cohort/'qa'/(row['key']+'.png'),stream.getvalue())
        thumb=sheet.copy();thumb.thumbnail((420,170));thumbnails.append(thumb)
    for start in range(0,len(thumbnails),12):
        items=thumbnails[start:start+12];page=Image.new('RGB',(1260,math.ceil(len(items)/3)*175),'white')
        for k,im in enumerate(items):page.paste(im,((k%3)*420,(k//3)*175))
        b=BytesIO();page.save(b,format='PNG');f.put(f.OUT/cohort/'qa'/f'contact-{start//12+1:02}.png',b.getvalue())
    return {'images':len(thumbnails),'selection':'all40official; synthetic first per font/variant plus first6success/first6failure post-completion'}
