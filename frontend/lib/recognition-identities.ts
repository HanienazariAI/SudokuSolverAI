/** Explicit approved versions; never trust a caller-supplied model identity. */
export const recognitionIdentities: Record<string,string> = {
 'recognition-group-ink-ocr-gridfix-v2.1':'9a3094f75faebd1154ca0ea34912c17bf1ecab7d0041b1ad5e766104d82c8349',
 'recognition-group-ink-ocr-gridfix-v2':'e161677fb8a76aaf4fd64f5c8c8838c93a5507d830c517e740ddd9e2dada261d',
 'recognition-ink-ocr-v1':'3a429c65dadc647313a394015a27fb7f81ac4106e1aebf6191bc83a2e5e1f5c4',
 'recognition-group-ink-ocr-v1':'b2291798b0d04d6d87b7b820948dacb0c25a69d24c4a6444922125c7c041eebf',
};
export function acceptedRecognitionIdentity(architecture:unknown,hash:unknown) {
 return typeof architecture==='string' && typeof hash==='string' &&
   Object.prototype.hasOwnProperty.call(recognitionIdentities,architecture) && recognitionIdentities[architecture]===hash;
}
