import {test} from 'node:test';
import assert from 'node:assert/strict';
import {acceptedRecognitionIdentity,recognitionIdentities} from '../lib/recognition-identities.ts';
import {decisionText} from '../lib/cell-analysis.ts';
test('new and rollback architectures require their own exact approved hash',()=>{
 const ids=Object.keys(recognitionIdentities);
 for(const id of ids) assert.equal(acceptedRecognitionIdentity(id,recognitionIdentities[id]),true);
 assert.equal(acceptedRecognitionIdentity(ids[0],recognitionIdentities[ids[1]]),false);
 for(const id of ['__proto__','unknown',null]) assert.equal(acceptedRecognitionIdentity(id,'x'),false);
 assert.equal(acceptedRecognitionIdentity(ids[1],'tampered'),false);
});
test('every new Group review/acceptance reason has understandable display copy',()=>{
 for(const key of ['immutable_baseline_conflict','unresolved_proposal_component','simultaneous_nonconflicting_proposal']){
  assert.ok(decisionText[key]?.length>35);assert.match(decisionText[key],/review|confirm/i);
 }
});
