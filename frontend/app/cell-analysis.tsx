import type {Recognition} from '../lib/sudoku';
import {agreement,decisionText,routeText} from '../lib/cell-analysis';
export default function CellAnalysis({cell,current,index}:{cell?:NonNullable<Recognition['cells']>[number];current:number;index:number}) {
 const value=(n:number|undefined)=>n===undefined?'Unavailable':n===0?'Blank':n===-1?'Invalid output':String(n);
 return <section className="cell-analysis" aria-label="AI Cell Analysis"><h3>AI Cell Analysis · R{Math.floor(index/9)+1}C{index%9+1}</h3>
 {!cell?<p>Manual entry — no OCR evidence. Current value: {value(current)}.</p>:<>
 <div className="cell-analysis-head"><img src={cell.cropUrl} alt={`Original cell R${Math.floor(index/9)+1}C${index%9+1}`} /><span>{agreement(cell.primary,cell.ocr?.prediction)}</span></div>
 <div className="model-cards"><div><small>Primary · HOG + SVM</small><strong>{value(cell.primary)}</strong></div><div><small>Backup · EasyOCR</small><strong>{cell.ocr?value(cell.ocr.prediction):'Not evaluated'}</strong></div></div>
 <p>Ink-OCR: <b>{cell.state==='uncertain'?`Uncertain (machine: ${value(cell.prediction)})`:value(cell.prediction)}</b> · Your current value: <b>{value(current)}</b></p>
 <p>{decisionText[cell.decision?.reason??'']??'Decision details unavailable.'}{cell.review?' Manual review required.':''}</p>
 {cell.review&&cell.routing?.includes('sudoku_conflict')&&<p>Conflicting clues remain in the row, column or box. Review the original image; solvability does not verify OCR.</p>}
 {cell.reviewGroup&&cell.reviewGroup.length>1&&<p>Linked review cells: {cell.reviewGroup.map(i=>`R${Math.floor(i/9)+1}C${i%9+1}`).join(', ')}</p>}
 <details><summary>Evidence and routing</summary><ul>{(cell.routing??[]).map(r=><li key={r}>{routeText[r]??r}</li>)}</ul>{!cell.ocr&&<p>Not evaluated by backup model.</p>}
 {cell.ocr&&<p>Raw backup text: {cell.ocr.raw.map(r=>JSON.stringify(r.text)).join(', ')||'(empty)'} · {cell.ocr.reason}</p>}
 <p>SVM class margins and OCR text scores are uncalibrated and use different scales; they are not accuracy percentages.</p><pre>{JSON.stringify({svm:cell.scores,ocr:cell.ocr?.raw},null,2)}</pre></details>
 </>}
 </section>;
}
