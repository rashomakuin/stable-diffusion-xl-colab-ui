def import_widgets(inpaint):
    return {"inpaint": inpaint.return_widgets()}

def import_values(inpaint):
    return {"inpaint": inpaint.collect_values()}
