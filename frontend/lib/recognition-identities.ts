/** Explicit approved versions; never trust a caller-supplied model identity. */
export const recognitionIdentities: Record<string,string> = {
 'recognition-group-ink-ocr-gridfix-v2':'07a87da33e5bcb1384fcde82374fa58915a3780c54beb946e5d28a8e8e53284f',
 'recognition-ink-ocr-v1':'3a429c65dadc647313a394015a27fb7f81ac4106e1aebf6191bc83a2e5e1f5c4',
 'recognition-group-ink-ocr-v1':'b2291798b0d04d6d87b7b820948dacb0c25a69d24c4a6444922125c7c041eebf',
};
export function acceptedRecognitionIdentity(architecture:unknown,hash:unknown) {
 return typeof architecture==='string' && typeof hash==='string' &&
   Object.prototype.hasOwnProperty.call(recognitionIdentities,architecture) && recognitionIdentities[architecture]===hash;
}
