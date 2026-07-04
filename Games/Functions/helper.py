import numpy as np

def addToArray(a, item):
    l = a.tolist()
    for i in l: 
        if (i == item).all(): 
            return a
        
    l.append(item)
    a = np.array(l)
    return a

def getTable(a):
    shape = a.shape
    table = ""
    for i in range(shape[0]):
        row = "\n|" 
        for j in range(shape[1]):
            row = row +  "{:.3f}".format(a[i, j]) + " |"
        table = table +  row
    return table
