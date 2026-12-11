export function agreement(primary: number | undefined, backup: number | undefined | null) {
  if(backup === undefined || backup === null) return 'Not evaluated by backup model';
  if(backup === -1) return 'Invalid backup output — manual review required';
  if(primary === undefined) return 'Primary prediction unavailable';
  return primary === backup ? 'Models agree' : 'Models disagree — manual review required';
}
export const decisionText: Record<string,string> = {
 immutable_baseline_conflict:'The backup suggestion conflicts with an existing primary clue. The original value is retained; please review this cell and its peers.',
 unresolved_proposal_component:'Several backup suggestions conflict with one another. None was chosen automatically; review the linked cells.',
 simultaneous_nonconflicting_proposal:'A valid backup digit was accepted after all eligible suggestions were checked together. Please still confirm the whole board.',
 retain_baseline:'Primary prediction retained under the fixed policy.',
 ink_and_valid_single_digit:'A predicted blank with ink was replaced by a valid backup digit.',
 unresolved_evidence:'Evidence remains unresolved; please review the original cell.',
 new_conflict_reject:'Replacement would introduce a Sudoku conflict; please review the clues.',
};
export const routeText: Record<string,string> = {blank_with_ink:'Predicted blank contains dark structure',low_margin_rank:'Among the five lowest nonblank SVM margins',sudoku_conflict:'Conflicting Sudoku clues'};
