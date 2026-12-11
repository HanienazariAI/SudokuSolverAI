"""Real candidate reasoning, with explicitly labeled search when deduction stalls."""
def explain(givens,solution):
    import time
    deadline=time.monotonic()+2.
    board=list(givens);steps=[]
    def options(i):
        peers=[j for j in range(81) if j!=i and (j//9==i//9 or j%9==i%9 or (j//27,j%9//3)==(i//27,i%9//3))]
        return [v for v in range(1,10) if v not in [board[j] for j in peers]],peers
    def search():
        if time.monotonic()>deadline:raise TimeoutError('Explanation search budget exceeded')
        if all(board):return board==solution
        choices={i:options(i) for i in range(81) if not board[i]}
        if any(not x[0] for x in choices.values()):return False
        i=min(choices,key=lambda k:(len(choices[k][0]),k));value=None;method='MRV search';unit_info=None
        if len(choices[i][0])==1:value=choices[i][0][0];method='Naked Single'
        else:
            units=[list(range(r*9,r*9+9)) for r in range(9)]+[[r*9+c for r in range(9)] for c in range(9)]+[[(br*3+r)*9+bc*3+c for r in range(3) for c in range(3)] for br in range(3) for bc in range(3)]
            for u,unit in enumerate(units):
                for d in range(1,10):
                    spots=[k for k in unit if k in choices and d in choices[k][0]]
                    if len(spots)==1:i=spots[0];value=d;method='Hidden Single';unit_info={'kind':('row','column','box')[u//9],'number':u%9+1,'indices':unit};break
                if value is not None:break
        candidates,peers=choices[i];trials=[value] if value is not None else candidates
        failed=[]
        for d in trials:
            excluded={str(v):[j for j in peers if board[j]==v] for v in range(1,10) if v not in candidates}
            text=('Only one legal candidate remains.' if method=='Naked Single' else 'This digit has only one possible location in a row, column or box.' if method=='Hidden Single' else 'Deduction stalled. MRV branches on the fewest candidates; this trial belongs to the successful search path, not a forced deduction.')
            step={'index':i,'row':i//9+1,'column':i%9+1,'value':d,'method':method,'candidates':candidates,
                  'excluded_by_cells':excluded,'title':method,'detail':f'R{i//9+1}C{i%9+1}: candidates {candidates}. {text}',
                  'board_before':list(board),'failed_search_trials':list(failed),'unit':unit_info}
            if unit_info:step['detail']+=f" Digit {d} has only one candidate cell in {unit_info['kind']} {unit_info['number']}."
            board[i]=d;steps.append(step)
            if search():return True
            steps.pop();board[i]=0;failed.append(d)
        return False
    if not search():raise ValueError('Explanation failed to reconstruct verified solution')
    return steps
