import matplotlib.pyplot as plt,runpy,sys,itertools
name=sys.argv[1];nums=itertools.count()
def save():
 plt.savefig(name+str(next(nums))+'.png',dpi=110);plt.close()
plt.show=save
runpy.run_path(name+'.py')
