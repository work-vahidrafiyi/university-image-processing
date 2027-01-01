import re,contextlib,matplotlib.pyplot as plt
from pathlib import Path
def save():
 plt.savefig('pet%d.png'%idx,dpi=100);plt.close()
plt.show=save
ns={}
for idx,cell in enumerate(re.split('^# %% .*\n',Path('petstudy.py').read_text(),flags=re.M)[1:]):
 print('cell',idx)
 with open('pet%d.txt'%idx,'w',buffering=1) as stream,contextlib.redirect_stdout(stream):exec(compile(cell,'cell'+str(idx),'exec'),ns)
