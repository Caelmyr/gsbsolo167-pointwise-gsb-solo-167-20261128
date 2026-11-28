"""Repeat actual thin-coating windows and stored native boundary positions."""
import numpy as np
from scipy.ndimage import binary_erosion

from .colour import luminance_from_frame,rgb_lab
from .coating import (USE_LABELS,USE_REPEAT_MODES,coating_region,dark_threshold,high_threshold,
                      point_reading,transmission_minimum)
from .cover import share
from .edges import edge_limit,fixed_edge_row,native_row_edges
from .spatial import read_polygon
from .values import InputError,integer,mapping,rounded,sequence,value_range


def saved_geometry(frame,guide):
    value=mapping(guide,"Saved coating evidence")
    spacing=value_range(value.get("scale_mm"),"Original detector scale",.001,10)
    if value.get("grid")!=list(frame.shape) or abs(spacing/frame.metadata.mm_per_pixel-1)>.005:
        raise InputError("Use an existing aligned coating image with the original detector spacing.")
    return value


def stored_use(guide):
    use=guide.get("use")
    return use if use in USE_LABELS else None


def saved_threshold(guide,use):
    recorded=guide.get("threshold")
    if recorded is not None:
        if use=="appearance":
            return value_range(recorded,"Saved original dark threshold",.01,.90)
        return value_range(recorded,"Saved relative transmission minimum",-.99,.99)
    if use=="appearance" and "surface_maximum" in guide:
        return dark_threshold(guide)
    if use=="transmission" and "relative_transmission_minimum" in guide:
        return transmission_minimum(guide)
    return None


def _missing(use,mode,mark_xy,control_xy,at_mark,at_control,limit,reason):
    measured=int(at_mark is not None)+int(at_control is not None)
    return {"use":use,"label":USE_LABELS[use],"required_light_mode":USE_REPEAT_MODES[use],"actual_light_mode":mode,
            "mark_xy":mark_xy,"intact_reference_xy":control_xy,
            "mark_original_light":float(at_mark) if at_mark is not None else None,
            "intact_original_light":float(at_control) if at_control is not None else None,
            "original_light_difference":None,"measured_original_points":measured,
            "surface_maximum":limit if use=="appearance" else None,
            "relative_transmission_minimum":limit if use=="transmission" else None,
            "verified":False,"missing":True,"reason":reason}


def claim_check(frame,guide,use):
    mark=sequence(guide.get("mark_xy"),"Saved mark position",2,2)
    control=sequence(guide.get("intact_reference_xy"),"Saved intact-film position",2,2)
    h,w=frame.shape
    mark_xy=[integer(mark[0],"Saved mark column",0,w-1),integer(mark[1],"Saved mark row",0,h-1)]
    control_xy=[integer(control[0],"Saved intact column",0,w-1),integer(control[1],"Saved intact row",0,h-1)]
    light,native=luminance_from_frame(frame)
    mode=frame.metadata.light_mode
    expected=USE_REPEAT_MODES[use]
    at_mark=point_reading(light,native,mark_xy)
    at_control=point_reading(light,native,control_xy)
    limit=saved_threshold(guide,use)
    source=guide.get("source_mode")
    if limit is None:
        return _missing(use,mode,mark_xy,control_xy,at_mark,at_control,None,
                        "Missing original evidence: the saved mark record does not carry this use's threshold.")
    if source!="reflected":
        return _missing(use,mode,mark_xy,control_xy,at_mark,at_control,limit,
                        "Missing original evidence: both uses source from an actual reflected initial photo.")
    if guide.get("source_mark_dark") is False:
        return _missing(use,mode,mark_xy,control_xy,at_mark,at_control,limit,
                        "Missing original evidence: the initial reflected photo did not measure the saved mark as a dark mark.")
    if guide.get("source_reference_measured") is False:
        return _missing(use,mode,mark_xy,control_xy,at_mark,at_control,limit,
                        "Missing original evidence: the initial reflected photo has no measured original pixel at the saved intact-film reference.")
    if mode!=expected:
        return _missing(use,mode,mark_xy,control_xy,at_mark,at_control,limit,
                        f"Missing original evidence: this use needs an actual {expected} repeat; the selected photo is {mode}.")
    if use=="appearance":
        if at_mark is None:
            return _missing(use,mode,mark_xy,control_xy,at_mark,at_control,limit,
                            "Missing original evidence: the reflected repeat has no measured original pixel at the saved mark.")
        verified=bool(at_mark<=limit)
        return {"use":use,"label":USE_LABELS[use],"required_light_mode":expected,"actual_light_mode":mode,
                "mark_xy":mark_xy,"intact_reference_xy":control_xy,
                "mark_original_light":float(at_mark),
                "intact_original_light":float(at_control) if at_control is not None else None,
                "original_light_difference":None,"measured_original_points":1,
                "surface_maximum":limit,"relative_transmission_minimum":None,
                "verified":verified,"missing":False,
                "reason":("The reflected repeat's measured original mark light is still at or below the original dark threshold."
                          if verified else "The reflected repeat's measured original mark light is above the original dark threshold.")}
    if at_mark is None or at_control is None:
        return _missing(use,mode,mark_xy,control_xy,at_mark,at_control,limit,
                        "Missing original evidence: the transmitted repeat has no measured original pixel at "
                        + ("the saved mark." if at_mark is None else "the saved intact-film point."))
    difference=at_mark-at_control
    verified=bool(difference>=limit)
    return {"use":use,"label":USE_LABELS[use],"required_light_mode":expected,"actual_light_mode":mode,
            "mark_xy":mark_xy,"intact_reference_xy":control_xy,
            "mark_original_light":float(at_mark),"intact_original_light":float(at_control),
            "original_light_difference":float(difference),"measured_original_points":2,
            "surface_maximum":None,"relative_transmission_minimum":limit,
            "verified":verified,"missing":False,
            "reason":("The transmitted repeat's measured original mark-to-intact light difference reaches the agreed lower limit."
                      if verified else "The transmitted repeat's measured original mark-to-intact light difference is below the agreed lower limit.")}


def repeat_mark(frame,params):
    guide=None
    if "mark_finding" in params:
        guide=saved_geometry(frame,params["mark_finding"])
        h,w=frame.shape
        x,y,r,b=sequence(guide.get("bounds_xyxy"),"Saved mark bounds",4,4)
        left=integer(x,"Original mark left",0,w-1)
        top=integer(y,"Original mark top",0,h-1)
        right=integer(r,"Original mark right",left,w-1)
        bottom=integer(b,"Original mark bottom",top,h-1)
        vertices,scope=coating_region(frame.shape,[left,top,right,bottom])
        low=dark_threshold(guide)
        high=high_threshold(guide)
        use=stored_use(guide)
        claim=None if use is None else claim_check(frame,guide,use)
    else:
        polygon,scope=read_polygon(params.get("points"),frame.shape)
        vertices=polygon.tolist()
        low=dark_threshold(params)
        high=high_threshold(params)
        use=None
        claim=None
    light,valid=luminance_from_frame(frame)
    observed=scope&valid
    dark=observed&(light<=low)
    bright=observed&(light>=high)
    values=light[observed]
    statistics={"expected_film_pixels":int(scope.sum()),"observed_film_pixels":int(observed.sum()),
                "original_coverage":share(observed.sum(),scope.sum()),"dark_original_pixels":int(dark.sum()),
                "bright_original_pixels":int(bright.sum()),"mean_original_film_light":rounded(values.mean(),6) if len(values) else None}
    report={
        "title":"Coating mark repeat","annotation":vertices,
        "statistics":statistics,
        "legend":"Reads the original measured window and ordinary dark and bright counts on the saved film geometry.",
    }
    if guide is not None and use is None:
        reason="Missing original evidence: this saved mark record does not declare a finding use."
        report["claim"]={"use":None,"label":None,"missing":True,"verified":False,"reason":reason}
        report["decision"]={"usable":False,"reason":reason}
        statistics["claim_verified"]=False
        statistics["claim_missing"]=True
    elif claim is not None:
        statistics["saved_use"]=claim["use"]
        statistics["claim_verified"]=claim["verified"]
        statistics["claim_missing"]=claim["missing"]
        report["finding_use"]={"use":use,"label":USE_LABELS[use],"source_light_mode":guide.get("source_mode")}
        report["claim"]=claim
        report["decision"]={"usable":bool(not claim["missing"]),"reason":claim["reason"]}
    return report,{"main":np.where(observed,light,np.nan),"support":observed,"selection":bright,"uncertain":scope&~valid}


def repeat_edge(frame,params):
    raw=params.get("edge_finding")
    saved=None
    if raw is None:
        y,left,right=fixed_edge_row(frame,params)
        cutoff=edge_limit(params)
    else:
        guide=saved_geometry(frame,raw)
        h,w=frame.shape
        y=integer(guide.get("original_row"),"Saved edge original row",0,h-1)
        a,b=sequence(guide.get("columns"),"Saved coating row bounds",2,2)
        left=integer(a,"Original first coating column",0,w-2)
        right=integer(b,"Original final coating column",left+1,w-1)
        cutoff=edge_limit(guide)
        saved=guide.get("edge")
    signed,seen=native_row_edges(frame,y,left,right)
    visible=seen&(abs(signed)>=cutoff)
    plane=np.full(frame.shape,np.nan)
    plane[y,seen]=signed[seen]
    observed=np.zeros(frame.shape,dtype=bool)
    observed[y]=seen
    selection=np.zeros(frame.shape,dtype=bool)
    selection[y]=visible
    point=None
    if saved:
        x=integer(saved.get("original_column"),"Saved actual edge position",left,right-1)
        point={"original_xy":[x,y],"measured_original_pair":bool(seen[x]),
               "signed_original_contrast":rounded(signed[x],7) if seen[x] else None}
    return {
        "title":"Coating edge repeat","annotation":[[left,y],[right,y]],
        "statistics":{"expected_original_pairs":right-left,"observed_edge_pairs":int(seen.sum()),
                      "above_edge_limit_pairs":int(visible.sum()),"original_coverage":share(seen.sum(),right-left)},
        "saved_edge_evidence":point,
        "legend":"Rechecks the originally measured neighbouring pixels on the saved coating row.",
    },{"main":plane,"support":observed,"selection":selection}


def intact_film(frame,params):
    corners,area=read_polygon(params.get("points"),frame.shape)
    light,valid=luminance_from_frame(frame)
    fields=rgb_lab(frame.rgb)
    measured=area&valid
    lower=value_range(params.get("surface_minimum",.25),"Minimum intact-film light",.01,.93)
    upper=value_range(params.get("surface_ceiling",.8),"Maximum intact-film light",lower,.99)
    accepted=measured&(light>=lower)&(light<=upper)
    levels=fields[accepted]
    return {
        "title":"Intact film reference range","annotation":corners.tolist(),
        "statistics":{"observed_window_pixels":int(measured.sum()),"intact_range_pixels":len(levels),
                      "mean_reference_L":rounded(levels[:,0].mean(),6) if len(levels) else None,
                      "median_reference_chroma":rounded(np.median(np.hypot(levels[:,1],levels[:,2])),6) if len(levels) else None},
        "legend":"Reports observed colour inside the selected original reference brightness interval.",
    },{"main":np.where(measured,light,np.nan),"support":measured,"selection":accepted}


def film_rim(frame,params):
    vertices,area=read_polygon(params.get("points"),frame.shape)
    width=integer(params.get("rim_px",2),"Original coating edge strip width",1,20)
    edge=area&~binary_erosion(area,iterations=width)
    light,valid=luminance_from_frame(frame)
    measured=edge&valid
    dark=measured&(light<=dark_threshold(params))
    rows=[{"original_row":int(y),"expected_pixels":int(edge[y].sum()),"measured_pixels":int(measured[y].sum()),
           "dark_pixels":int(dark[y].sum())} for y in np.flatnonzero(edge.any(axis=1))]
    return {
        "title":"Original coated rim shade","annotation":vertices.tolist(),
        "statistics":{"rim_expected_pixels":int(edge.sum()),"rim_observed_pixels":int(measured.sum()),
                      "rim_dark_original_pixels":int(dark.sum())},
        "rows":rows,"legend":"Measures dark original evidence and native coverage at the marked border.",
    },{"main":np.where(measured,light,np.nan),"support":measured,"selection":dark,"uncertain":edge&~valid}


def paired_film(first,second,params):
    if first.shape!=second.shape or abs(first.metadata.mm_per_pixel/second.metadata.mm_per_pixel-1)>.005:
        raise InputError("Choose film images already aligned at one detector spacing.")
    vertices,area=read_polygon(params.get("points"),first.shape)
    a,sa=luminance_from_frame(first)
    b,sb=luminance_from_frame(second)
    measured=area&sa&sb
    minimum=value_range(params.get("delta_light",.14),"Minimum raw brightness change",.01,.93)
    difference=b-a
    increased=measured&(difference>=minimum)
    decreased=measured&(difference<=-minimum)
    return {
        "title":"Paired original film light","annotation":vertices.tolist(),
        "statistics":{"jointly_measured_pixels":int(measured.sum()),"originally_brighter_in_repeat":int(increased.sum()),
                      "originally_darker_in_repeat":int(decreased.sum())},
        "legend":"Reports changed original light on two already aligned coating images.",
    },{"main":np.where(measured,difference,np.nan),"support":measured,"selection":increased|decreased,
       "uncertain":area&~measured}


def coated_area(frame,params):
    vertices,area=read_polygon(params.get("points"),frame.shape)
    light,valid=luminance_from_frame(frame)
    measured=area&valid
    bright=measured&(light>=high_threshold(params))
    size=frame.metadata.mm_per_pixel
    return {
        "title":"Observed bright film area","annotation":vertices.tolist(),
        "statistics":{"measured_original_pixels":int(measured.sum()),"bright_film_pixels":int(bright.sum()),
                      "measured_bright_area_mm2":rounded(bright.sum()*size**2,6),
                      "original_coverage":share(measured.sum(),area.sum())},
        "legend":"Measures the actual bright area on the original detector plane.",
    },{"main":np.where(measured,light,np.nan),"support":measured,"selection":bright}
