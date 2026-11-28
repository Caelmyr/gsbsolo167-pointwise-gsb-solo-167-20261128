"""Native thin-film edge and original transverse light profile."""
import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .coating import dark_threshold
from .cover import share,summaries
from .spatial import image_points,read_polygon
from .values import InputError,integer,rounded,value_range


def edge_limit(params):
    return value_range(params.get("edge_minimum",.16),"Minimum visible coating edge contrast",.01,.90)


def fixed_edge_row(frame,params):
    h,w=frame.shape
    marks=image_points(params.get("points") or [[w*.12,h*.47],[w*.89,h*.47]],frame.shape,
                       "Original coated edge row",2,2)
    p=np.clip(np.rint(marks).astype(int),[0,0],[w-1,h-1])
    if p[0,1]!=p[1,1]:
        raise InputError("Use two positions on the same original coating row.")
    left,right=sorted(int(x) for x in p[:,0])
    if right-left<3:
        raise InputError("The original edge line needs at least four pixels.")
    return int(p[0,1]),left,right


def native_row_edges(frame,y,left,right):
    light,native=luminance_from_frame(frame)
    signed=np.zeros(frame.shape[1])
    signed[:-1]=light[y,1:]-light[y,:-1]
    known=np.zeros(frame.shape[1],dtype=bool)
    known[left:right]=native[y,left:right]&native[y,left+1:right+1]
    return signed,known


def coating_edge_ledger(frame,params):
    y,left,right=fixed_edge_row(frame,params)
    signed,known=native_row_edges(frame,y,left,right)
    cutoff=edge_limit(params)
    indices=np.flatnonzero(known&(abs(signed)>=cutoff))
    features=[{"original_column":int(x),"left_xy":[int(x),y],"right_xy":[int(x+1),y],
               "signed_original_contrast":rounded(signed[x],7)} for x in indices]
    picked=max(features,key=lambda x:abs(x["signed_original_contrast"]),default=None)
    scope=np.zeros(frame.shape,dtype=bool)
    scope[y]=known
    main=np.full(frame.shape,np.nan)
    main[y,known]=signed[known]
    active=np.zeros(frame.shape,dtype=bool)
    active[y,indices]=True
    guide={
        "grid":list(frame.shape),"scale_mm":frame.metadata.mm_per_pixel,"original_row":y,
        "columns":[left,right],"edge_minimum":cutoff,"edge":picked,
    }
    return {
        "title":"Coating edge ledger","annotation":[[left,y],[right,y]],
        "statistics":{"expected_original_pairs":right-left,"measured_original_pairs":int(known.sum()),
                      "listed_original_edges":len(features)},
        "edges":features,"guidance":guide,
        "legend":"Shows the signed contrast of measured adjacent original pixels and stores the strongest actual pair.",
    },{"main":main,"support":scope,"selection":active}


def coating_profile(frame,params):
    y,left,right=fixed_edge_row(frame,params)
    light,native=luminance_from_frame(frame)
    signed,known=native_row_edges(frame,y,left,right)
    band=np.zeros(frame.shape,dtype=bool)
    band[y,left:right+1]=True
    actual=band&native
    columns=list(range(left,right+1))
    return {
        "title":"Original transverse coating profile","annotation":[[left,y],[right,y]],
        "statistics":{"native_profile_pixels":int(actual.sum()),"native_adjacent_pairs":int(known.sum()),
                      "original_coverage":share(actual.sum(),band.sum())},
        "profile":{"original_columns":columns,
                   "luminance":[rounded(light[y,x],7) if actual[y,x] else None for x in columns],
                   "next_pixel_difference":[rounded(signed[x],7) if known[x] else None for x in columns]},
        "legend":"Reports the native light values and measured adjacent change across the coating.",
    },{"main":np.where(actual,light,np.nan),"support":actual,"path":band,"selection":actual}


def dark_films(frame,params):
    vertices,area=read_polygon(params.get("points"),frame.shape)
    light,native=luminance_from_frame(frame)
    measured=area&native
    dark=measured&(light<=dark_threshold(params))
    pieces,count=label(dark)
    floor=integer(params.get("minimum_pixels",6),"Minimum native dark-film area",1,25000)
    rows=summaries(pieces,light,frame.metadata.mm_per_pixel,floor,80)
    keep=np.isin(pieces,[record["patch"] for record in rows])
    return {
        "title":"Original dark coating regions","annotation":vertices.tolist(),
        "statistics":{"original_film_pixels":int(measured.sum()),"dark_regions":count,
                      "reported_dark_regions":len(rows),"native_dark_pixels":int(keep.sum())},
        "regions":rows,"legend":"Maps original dark connected regions actually seen in the marked coating area.",
    },{"main":np.where(measured,light,np.nan),"support":measured,"selection":keep,"uncertain":area&~native}
