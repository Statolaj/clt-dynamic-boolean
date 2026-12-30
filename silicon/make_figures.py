"""Scientific plots and vector ROI annotations; no source-image reconstruction."""
from pathlib import Path
import io, json
from PIL import Image
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'black_silicon_figures';DATA=ROOT/'analysis/data'
PANELS=[1.5,2,3,5,10,15];MODELS=['CSR','Thomas','Matern_cluster','Matern_II','Perturbed_lattice']
COLORS=['#3b6fb6','#d62728','#a66ab7','#009e73','#d55e00']
LABELS=['CSR','Thomas','Matérn cluster','Matérn II','Perturbed lattice']
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def source_figure():
    import fitz
    src=fitz.open(ROOT/'source/Iandolo_Figure_1_original.pdf');scale=src[0].rect.width/627
    # The working montage adds 30 horizontal and 13 vertical pixels; the six
    # panel images retain the source raster scale. The overlay is excluded by ROIs.
    out=fitz.open();p=out.new_page(width=src[0].rect.width,height=577*scale)
    # Embed only the displayed pixels, avoiding unrelated source text in PDF extraction.
    png=io.BytesIO()
    with Image.open(ROOT/'source/original_figure.png') as original:
        original.crop((0,0,627,577)).save(png,format='PNG')
    p.insert_image(p.rect,stream=png.getvalue())
    rois=pd.read_csv(DATA/'roi_manifest.csv');mapped=[]
    for row in rois.itertuples():
        rect=[row.left-30,row.top-13,row.right-30,row.bottom-13]
        p.draw_rect(fitz.Rect([v*scale for v in rect]),color=(1,0,0),width=.85,overlay=True)
        mapped.append({'panel':row.panel,'source_raster_rectangle':rect})
    out.save(OUT/'Iandolo_Figure_1_ROIs.pdf',deflate=True)
    p.get_pixmap(matrix=fitz.Matrix(2,2)).save(OUT/'Iandolo_Figure_1_ROIs.png')
    (ROOT/'source/roi_mapping.json').write_text(json.dumps({'working_to_source_offset':[-30,-13],'source_pixels_per_working_pixel':1,'source_figure_crop_height':577,'regions':mapped},indent=2))

from scipy.ndimage import gaussian_filter, gaussian_laplace, maximum_filter
from analysis.code import shared_clock

DISK = '#a13f30'
PIXEL = '#202326'
BLUE = '#3673b6'
plt.rcParams.update({'font.size':9.0,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':9})

def panel_data(curves, panel, model, dimension):
    return curves[(curves.panel == panel) & (curves.model == model) &
                  (curves.dimension == dimension)].sort_values('u')

def figure_construction():
    g=np.load(DATA/'gray_3.npy')
    p=pd.read_csv(DATA/'particles_3.csv',float_precision='round_trip')
    unit=200/23
    fig,axes=plt.subplots(1,3,figsize=(9.6,2.46),layout='constrained',sharey=True)
    h,w=g.shape
    # Catalogue coordinates are source-pixel centres indexed from zero.
    extent=(-.5*unit,(w-.5)*unit,(h-.5)*unit,-.5*unit)
    for ax in axes[:2]:
        ax.imshow(g,cmap='gray',vmin=0,vmax=1,extent=extent,interpolation='nearest')
    norm=Normalize(0,1.5)
    cmap=plt.get_cmap('viridis')
    for row in p.itertuples():
        axes[1].add_patch(Circle((row.x_px*unit,row.y_px*unit),
            row.raw_radius_px*unit,fill=False,edgecolor='#f53d29',lw=1.0))
    for row in p.sort_values('arrival',ascending=False).itertuples():
        axes[2].add_patch(Circle((row.x_px*unit,row.y_px*unit),row.raw_radius_px*unit,
                                color=cmap(norm(row.arrival)),ec='none'))
    for ax,title in zip(axes,['Frozen 3-minute region','50 detected disks','Disk arrival marks']):
        ax.set(xlim=(extent[0],extent[1]),ylim=(extent[2],extent[3]),aspect='equal',
               title=title,xlabel='$x$ (nm)',xticks=[0,500,1000,1500],yticks=[0,500,1000])
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel('$y$ (nm)')
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=axes[2],fraction=.045,pad=.02,
                    ticks=[0,.75,1.5],shrink=.85)
    cb.ax.tick_params(labelsize=8)
    fig.savefig(OUT/'disk_construction_3min.pdf',bbox_inches='tight',pad_inches=.03)
    plt.close(fig)

def set_axes(ax, title):
    ax.set(title=title,xlim=(0,1.5),ylim=(0,100),xticks=[0,.5,1,1.5],
           yticks=[0,50,100])
    ax.grid(axis='y',alpha=.22,linewidth=.65)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8,length=3,pad=2)

def model_panel(ax, data, panel, dimension):
    for model,color,name in zip(MODELS,COLORS,LABELS):
        s=panel_data(data,panel,model,dimension)
        ax.step(s.u,s['mean'],where='post',color=color,lw=1.1,label=name)
    s=panel_data(data,panel,'CSR',dimension)
    ax.step(s.u,s.observed,where='post',color=PIXEL,ls='-',lw=1.9,label='Observed disks',zorder=5)
    set_axes(ax,f'{panel:g} min')

def disk_overview(curves):
    for dim in [0,1]:
        fig,axs=plt.subplots(2,3,figsize=(9.4,4.1),sharex=True,sharey=True,layout='constrained')
        for ax,t in zip(axs.flat,PANELS): model_panel(ax,curves,t,dim)
        fig.supylabel(f'$H_{dim}$ count',fontsize=10)
        axs[-1,1].set_xlabel('Filtration $u$',fontsize=10)
        handles,names=axs.flat[0].get_legend_handles_labels()
        fig.legend(handles,names,loc='outside lower center',ncol=6,fontsize=8,frameon=False)
        fig.savefig(OUT/f'disk_curves_H{dim}.pdf',bbox_inches='tight')
        plt.close(fig)

def pixel_panel(ax,curves,comparison_events,t,dim):
    s=panel_data(curves,t,'Pixel_permutation',dim)
    ax.step(s.u,s['mean'],where='post',lw=1.45,color=BLUE,label='Permutation mean')
    ax.step(s.u,s.observed,where='post',lw=1.3,color=PIXEL,label='Observed pixels')
    if dim==0:
        disk=comparison_events[comparison_events.etch_min == t]
        ax.step(disk.u,disk.shared_disk_H0,where='post',lw=1.9,ls=':',color=DISK,
                label='Observed disks (shared clock)')
    set_axes(ax,f'{t:g} min')

def pixel_overview(curves,comparison_events):
    for dim in [0,1]:
        fig,axs=plt.subplots(3,2,figsize=(4.8,5.25),sharex=True,sharey=True,layout='constrained')
        for ax,t in zip(axs.flat,PANELS): pixel_panel(ax,curves,comparison_events,t,dim)
        fig.suptitle(['Connected components ($H_0$)','Enclosed holes ($H_1$)'][dim],fontsize=13)
        fig.supxlabel('Filtration $u$',fontsize=10)
        fig.supylabel('Betti number',fontsize=10)
        if dim==0: handles,names=axs.flat[0].get_legend_handles_labels()
        fig.savefig(OUT/f'pixel_curves_H{dim}.pdf',bbox_inches='tight',pad_inches=.035)
        plt.close(fig)
    fig=plt.figure(figsize=(8.7,.30))
    fig.legend(handles,names,loc='center',ncol=3,frameon=False,fontsize=11)
    fig.savefig(OUT/'pixel_curve_legend.pdf',bbox_inches='tight',pad_inches=.035)
    plt.close(fig)

def comparison(marks, events):
    g=np.load(DATA/'gray_3.npy')
    A=shared_clock.pixel_arrivals(g)
    h,w=g.shape
    p=marks[marks.etch_min == 3]
    interval=events[(events.etch_min == 3) & events.u.between(*shared_clock.WINDOW)]
    times=interval.u
    # Check saved detector outputs against the actual 3 x 3 x 3 peak rule.
    scales=np.linspace(2.,14.,16);dark=gaussian_filter(1.-g,1.)
    responses=np.stack([-s*s*gaussian_laplace(dark,s) for s in scales],axis=-1)
    local=maximum_filter(responses,size=3)
    for z in p.itertuples():
        j=np.argmin(abs(scales-z.raw_radius_px/np.sqrt(2)))
        ix=int(z.y_px),int(z.x_px),j
        assert np.isclose(z.raw_radius_px,np.sqrt(2)*scales[j]) and responses[ix]>.065
        assert np.isclose(responses[ix],local[ix],atol=1e-14,rtol=0)

    fig=plt.figure(figsize=(8.9,4.15),layout='constrained')
    specs=fig.add_gridspec(2,2,height_ratios=[1.55,1])
    for i,(values,title,style,color) in enumerate([(interval.shared_disk_H0,'Disks on the pixel clock',':',DISK),
                                                  (interval.pixel_H0,'Pixel approximation','-',PIXEL)]):
        ax=fig.add_subplot(specs[0,i])
        ax.step(times,values,where='post',ls=style,color=color,lw=2.0)
        ticks=[.25,.375,.50,.625,.75]
        ax.set(title=title,xlim=(.25,.75),ylim=(0,50),xticks=ticks,xticklabels=['0.25','','0.50','','0.75'],
               yticks=[0,10,20,30,40,50],xlabel='Filtration $u$',ylabel='$H_0$ count')
        ax.grid(axis='y',alpha=.2)
        masks=specs[1,i].subgridspec(1,3,wspace=.045)
        for j,t in enumerate([.25,.50,.75]):
            bx=fig.add_subplot(masks[0,j])
            if i==0:
                for v in p[p.shared_arrival<=t].itertuples():
                    bx.add_patch(Circle((v.x_px,v.y_px),v.raw_radius_px,ec='none',fc=PIXEL))
            else:
                bx.imshow(A>t,extent=(-.5,w-.5,h-.5,-.5),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            count=int(values[interval.u==t].item())
            bx.set(xlim=(-.5,w-.5),ylim=(h-.5,-.5),aspect='equal',xticks=[],yticks=[])
            for sp in bx.spines.values(): sp.set_visible(True);sp.set_color('#a1a7a9');sp.set_linewidth(.6)
            bx.set_title(f'$u={t:.2f}$',fontsize=8)
            bx.set_xlabel(f'{count} components',fontsize=8,labelpad=2)
    fig.savefig(OUT/'comparison_3min_H0.pdf',bbox_inches='tight',pad_inches=.04)
    plt.close(fig)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--curves-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.curves_only:
        ref = ROOT / "reference"
        events = pd.read_csv(ref/"shared_clock_H0_curves.csv", float_precision="round_trip")
        curves = pd.read_csv(ref/"curve_means.csv", float_precision="round_trip")
    else:
        curves = pd.read_csv(DATA/"curve_means.csv", float_precision="round_trip")
        if all((ROOT/"source"/f).is_file() for f in ["Iandolo_Figure_1_original.pdf","original_figure.png"]):
            source_figure()
        else:
            print("Figure 12 skipped. Supply the two original source files to draw the overlays.")
        figure_construction()
        marks, events = shared_clock.run(DATA)
        comparison(marks, events)
    disk_overview(curves)
    pixel_overview(curves, events)
