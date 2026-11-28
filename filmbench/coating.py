"""Native thin-coating window measurements and stored optical witness positions."""
import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame,rgb_lab
from .cover import share,summaries
from .spatial import image_points,read_polygon
from .values import InputError,integer,rounded,value_range


USE_LABELS={
    "appearance":"Frontal appearance mark",
    "transmission":"In-situ relative transmission evidence",
}
USE_REPEAT_MODES={"appearance":"reflected","transmission":"transmitted"}
_USE_ALIASES={
    "appearance":"appearance","frontal appearance":"appearance","frontalappearance":"appearance",
    "frontal":"appearance","surface appearance":"appearance","appearance mark":"appearance",
    "transmission":"transmission","relative transmission":"transmission",
    "relative transmission evidence":"transmission","transmitted":"transmission",
    "transmission evidence":"transmission","in situ relative transmission evidence":"transmission",
}


def finding_use(params):
    raw=params.get("use",params.get("finding_use","appearance"))
    if not isinstance(raw,str):
        raise InputError("Selected use must be appearance or transmission.")
    key=" ".join(raw.strip().lower().replace("-"," ").replace("_"," ").split())
    use=_USE_ALIASES.get(key)
    if use is None:
        raise InputError("Selected use must be appearance or transmission.")
    return use


def transmission_minimum(params):
    raw=params.get("relative_transmission_minimum",params.get("transmission_minimum",.14))
    if raw is None:
        raw=.14
    return value_range(raw,"Minimum relative transmission difference",-.99,.99)


def use_threshold(use,params):
    return dark_threshold(params) if use=="appearance" else transmission_minimum(params)


def dark_threshold(params):
    return value_range(params.get("surface_maximum",.18),"Maximum original surface-mark light",.01,.90)


def high_threshold(params):
    return value_range(params.get("bright_minimum",.55),"Minimum original bright-film light",.03,.97)


def point_reading(light,native,point):
    x,y=point
    return float(light[y,x]) if native[y,x] else None


def coat_bounds(shape,xy,radius):
    h,w=shape
    x,y=xy
    return [max(0,x-radius),max(0,y-radius),min(w-1,x+radius),min(h-1,y+radius)]


def coating_region(shape,bounds):
    x0,y0,x1,y1=bounds
    wanted=np.zeros(shape,dtype=bool)
    wanted[y0:y1+1,x0:x1+1]=True
    return [[x0,y0],[x1,y0],[x1,y1],[x0,y1]],wanted


def mark_ledger(frame,params):
    h,w=frame.shape
    data=params.get("points") or [[w*.38,h*.48],[w*.57,h*.48]]
    p=image_points(data,frame.shape,"Original mark and intact-film reference",2,2)
    mark,reference=np.clip(np.rint(p).astype(int),[0,0],[w-1,h-1])
    if np.array_equal(mark,reference):
        raise InputError("Use distinct original positions for the surface mark and intact film.")
    use=finding_use(params)
    radius=integer(params.get("window_radius_px",8),"Original mark window radius",1,25)
    bounds=coat_bounds(frame.shape,mark.tolist(),radius)
    annotation,area=coating_region(frame.shape,bounds)
    light,native=luminance_from_frame(frame)
    present=area&native
    dark=present&(light<=dark_threshold(params))
    high=present&(light>=high_threshold(params))
    known=point_reading(light,native,mark)
    control=point_reading(light,native,reference)
    dark_limit=dark_threshold(params)
    source_mark_dark=known is not None and known<=dark_limit
    source_reference_measured=control is not None
    guide={
        "grid":list(frame.shape),"scale_mm":frame.metadata.mm_per_pixel,
        "bounds_xyxy":bounds,"mark_xy":mark.tolist(),"intact_reference_xy":reference.tolist(),
        "measured_mark_original_light":known,"measured_intact_original_light":control,
        "surface_maximum":dark_limit,"bright_minimum":high_threshold(params),
        "source_mode":frame.metadata.light_mode,"use":use,
        "threshold":use_threshold(use,params),
        "source_mark_dark":bool(source_mark_dark),
        "source_reference_measured":bool(source_reference_measured),
    }
    origin={
        "capture_id":None,
        "captured_at":frame.metadata.captured_at,
        "name":frame.metadata.name,
        "light_mode":frame.metadata.light_mode,
        "use":use,"use_label":USE_LABELS[use],
        "mark_xy":mark.tolist(),"intact_reference_xy":reference.tolist(),
        "measured_mark_original_light":known,"measured_intact_original_light":control,
        "window_radius_px":radius,"bounds_xyxy":bounds,
        "threshold":use_threshold(use,params),
    }
    if frame.metadata.light_mode!="reflected":
        decision={"usable":False,"reason":("Missing original evidence: both uses source from an actual reflected "
                                           "initial photo, but this photo is recorded as "+frame.metadata.light_mode+"."),
                  "missing":True}
    elif not source_mark_dark:
        decision={"usable":False,"missing":True,
                  "reason":"Missing original evidence: the initial reflected photo does not measure the saved mark at or below the original dark threshold."}
    elif not source_reference_measured:
        decision={"usable":False,"missing":True,
                  "reason":"Missing original evidence: the initial reflected photo has no measured original pixel at the saved intact-film reference."}
    else:
        decision={"usable":False,"missing":False,
                  "reason":("This first-photo record archives the initial reflected source and the selected use. "
                            "Verify the claim on an aligned "+USE_REPEAT_MODES[use]+" repeat.")}
    return {
        "title":"Coating mark ledger","annotation":annotation,
        "statistics":{"window_expected_pixels":int(area.sum()),"window_original_pixels":int(present.sum()),
                      "dark_original_pixels":int(dark.sum()),"bright_original_pixels":int(high.sum()),
                      "original_mark_light":rounded(known,6) if known is not None else None,
                      "original_intact_light":rounded(control,6) if control is not None else None,
                      "original_light_difference":rounded(known-control,6) if known is not None and control is not None else None},
        "finding_use":{"use":use,"label":USE_LABELS[use],"source_light_mode":frame.metadata.light_mode,
                       "repeat_source_light_mode":USE_REPEAT_MODES[use],"threshold":use_threshold(use,params)},
        "initial_photo":origin,
        "decision":decision,
        "guidance":guide,"legend":("Records the initial-photo identity, actual light type, both whole-image original coordinates, "
                                   "the relevant threshold and the selected use. This first-photo record is kept in both uses."),
    },{"main":np.where(present,light,np.nan),"support":present,"selection":dark,"uncertain":area&~native}


def coat_clusters(frame,params):
    vertices,area=read_polygon(params.get("points"),frame.shape)
    light,native=luminance_from_frame(frame)
    observed=area&native
    bright=observed&(light>=high_threshold(params))
    ids,n=label(bright)
    minimum=integer(params.get("minimum_pixels",6),"Minimum bright-film island size",1,25000)
    rows=summaries(ids,light,frame.metadata.mm_per_pixel,minimum,65)
    kept=np.isin(ids,[row["patch"] for row in rows])
    return {
        "title":"Bright transmitted coating islands","annotation":vertices.tolist(),
        "statistics":{"original_covered_pixels":int(observed.sum()),"bright_original_islands":n,
                      "reported_islands":len(rows),"reported_island_pixels":int(kept.sum())},
        "islands":rows,"legend":"Shows bright connected regions actually measured on this film image.",
    },{"main":np.where(observed,light,np.nan),"support":observed,"selection":kept}


def tone_cells(frame,params):
    vertices,area=read_polygon(params.get("points"),frame.shape)
    light,native=luminance_from_frame(frame)
    lab=rgb_lab(frame.rgb)
    measured=area&native
    width=integer(params.get("cell_px",16),"Original coating cell width",3,100)
    cells=[]
    for y in range(0,frame.shape[0],width):
        for x in range(0,frame.shape[1],width):
            ix=np.s_[y:y+width,x:x+width]
            support=measured[ix]
            if support.any():
                colours=lab[ix][support]
                primary=colours.mean(axis=0)
                cells.append({"original_x":x,"original_y":y,"measured_original_pixels":int(support.sum()),
                              "lightness":rounded(primary[0],6),"colour_chroma":rounded(np.hypot(primary[1],primary[2]),6)})
    return {
        "title":"Original coating tone cells","annotation":vertices.tolist(),
        "statistics":{"reported_cells":len(cells),"original_window_pixels":int(area.sum()),
                      "native_window_pixels":int(measured.sum()),"original_coverage":share(measured.sum(),area.sum())},
        "cells":cells,"legend":"Reads image lightness and colour from native pixels in fixed original detector cells.",
    },{"main":np.where(measured,light,np.nan),"support":measured,"selection":measured}
