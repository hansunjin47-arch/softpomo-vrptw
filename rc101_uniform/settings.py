late={'Pure_U01':2.5,'Pure_U02':10,'Raw_U03':5,'B_U04':5,'Raw_U05':5,'B_U06':5,'Event_U07':5,'Event_U08':5}
jobs={name:('uniform' if name.startswith('Pure') else 'raw_uniform' if name[-2:] in ('05','06','08') else 'guided_uniform',0.) for name in late}
def gate(label):
    return 'event' if label.startswith('Event') else 'new' if label.startswith('B_') else 'always'
