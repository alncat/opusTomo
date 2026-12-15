import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import subprocess
import sys

from scipy.spatial.distance import cdist, pdist
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from adjustText import adjust_text

from . import utils
log = utils.log

def parse_loss(f):
    '''Parse loss from run.log'''
    lines = open(f).readlines()
    lines = [x for x in lines if '====' in x]
    try:
        loss = [x.strip().split()[-1] for x in lines]
        loss = np.asarray(loss).astype(np.float32)
        print(loss)
    except:
        loss = [x.split()[-4][:-1] for x in lines]
        loss = np.asarray(loss).astype(np.float32)
        print(loss)
    return loss

def parse_loss_vanilla(f, prefix):
    '''Parse loss from run.log'''
    lines = open(f).readlines()
    lines = [x for x in lines if prefix in x]
    loss = [x.split()[10][:-1] for x in lines if 'loss' in x]
    loss = np.asarray(loss).astype(np.float32)
    print(prefix, " losses: ", loss)
    return loss

### Dimensionality reduction ###

def run_pca(z):
    pca = PCA(z.shape[1])
    pca.fit(z)
    log('Explained variance ratio:')
    log(pca.explained_variance_ratio_)
    pc = pca.transform(z)
    return pc, pca

def get_pc_traj(pca, zdim, numpoints, dim, start, end, percentiles=None):
    '''
    Create trajectory along specified principle component

    Inputs:
        pca: sklearn PCA object from run_pca
        zdim (int)
        numpoints (int): number of points between @start and @end
        dim (int): PC dimension for the trajectory (1-based index)
        start (float): Value of PC{dim} to start trajectory
        end (float): Value of PC{dim} to stop trajectory
        percentiles (np.array or None): Define percentile array instead of np.linspace(start,stop,numpoints)

    Returns:
        np.array (numpoints x zdim) of z values along PC
    '''
    if percentiles is not None:
        assert len(percentiles) == numpoints
    traj_pca = np.zeros((numpoints,zdim))
    traj_pca[:,dim-1] = np.linspace(start, end, numpoints) if percentiles is None else percentiles
    ztraj_pca = pca.inverse_transform(traj_pca)
    return ztraj_pca

def run_tsne(z, n_components=2, perplexity=1000):
    if len(z) > 10000:
        log('WARNING: {} datapoints > {}. This may take awhile.'.format(len(z), 10000))
    z_embedded = TSNE(n_components=n_components, perplexity=perplexity).fit_transform(z)
    return z_embedded

def run_umap(z, **kwargs):
    import umap # CAN GET STUCK IN INFINITE IMPORT LOOP
    reducer = umap.UMAP(**kwargs)
    z_embedded = reducer.fit_transform(z)
    return z_embedded

### Clustering ###

def cluster_kmeans(z, K, on_data=True, reorder=True, random_state=0):
    '''
    Cluster z by K means clustering
    Returns cluster labels, cluster centers
    If reorder=True, reorders clusters according to agglomerative clustering of cluster centers
    '''
    kmeans = KMeans(n_clusters=K,
                    random_state=random_state,
                    max_iter=100)
    labels = kmeans.fit_predict(z)
    centers = kmeans.cluster_centers_

    if on_data:
        centers, centers_ind = get_nearest_point(z, centers)

    if reorder:
        g = sns.clustermap(centers)
        reordered = g.dendrogram_row.reordered_ind
        plt.close(g.fig) # only the ordering is needed; the figure would otherwise stay open
        centers = centers[reordered]
        if on_data: centers_ind = centers_ind[reordered]
        tmp = {k:i for i,k in enumerate(reordered)}
        labels = np.array([tmp[k] for k in labels])
    return labels, centers

def cluster_sphere_kmeans(z, K, on_data=True, reorder=True):
    '''
    Cluster z by K means clustering
    Returns cluster labels, cluster centers
    If reorder=True, reorders clusters according to agglomerative clustering of cluster centers
    '''
    kmeans = KMeans(n_clusters=K,
                    random_state=0,
                    max_iter=10)
    labels = kmeans.fit_predict(z)
    centers = kmeans.cluster_centers_

    if on_data:
        centers, centers_ind = get_nearest_point(z, centers)

    if reorder:
        g = sns.clustermap(centers)
        reordered = g.dendrogram_row.reordered_ind
        plt.close(g.fig) # only the ordering is needed; the figure would otherwise stay open
        centers = centers[reordered]
        if on_data: centers_ind = centers_ind[reordered]
        tmp = {k:i for i,k in enumerate(reordered)}
        labels = np.array([tmp[k] for k in labels])
    return labels, centers

def cluster_gmm(z, K, on_data=True, random_state=None, **kwargs):
    '''
    Cluster z by a K-component full covariance Gaussian mixture model

    Inputs:
        z (Ndata x zdim np.array): Latent encodings
        K (int): Number of clusters
        on_data (bool): Compute cluster center as nearest point on the data manifold
        random_state (int or None): Random seed used for GMM clustering
        **kwargs: Additional keyword arguments passed to sklearn.mixture.GaussianMixture

    Returns:
        np.array (Ndata,) of cluster labels
        np.array (K x zdim) of cluster centers
    '''
    clf = GaussianMixture(n_components=K, covariance_type='full', random_state=None, **kwargs)
    labels = clf.fit_predict(z)
    centers = clf.means_
    if on_data:
        centers, centers_ind = get_nearest_point(z, centers)
    return labels, centers

def get_nearest_point(data, query):
    '''
    Find closest point in @data to @query
    Return datapoint, index
    '''
    ind = cdist(query, data).argmin(axis=1)
    return data[ind], ind

### HELPER FUNCTIONS FOR INDEX ARRAY MANIPULATION

def convert_original_indices(ind, N_orig, orig_ind):
    '''
    Convert index array into indices into the original particle stack
    ''' # todo -- finish docstring
    return np.arange(N_orig)[orig_ind][ind]

def combine_ind(N, sel1, sel2, kind='intersection'):
    # todo -- docstring
    if kind == 'intersection':
        ind_selected = set(sel1) & set(sel2)
    elif kind == 'union':
        ind_selected = set(sel1) | set(sel2)
    else:
        raise RuntimeError(f"Mode {kind} not recognized. Choose either 'intersection' or 'union'")
    ind_selected_not = np.array(sorted(set(np.arange(N)) - ind_selected))
    ind_selected = np.array(sorted(ind_selected))
    return ind_selected, ind_selected_not

def get_ind_for_cluster(labels, selected_clusters):
    '''Return index array of the selected clusters

    Inputs:
        labels: np.array of cluster labels for each particle
        selected_clusters: list of cluster labels to select

    Return:
        ind_selected: np.array of particle indices with the desired cluster labels

    Example usage:
        ind_keep = get_ind_for_cluster(kmeans_labels, [0,4,6,14])
    '''
    ind_selected = np.array([i for i,label in enumerate(labels) if label in selected_clusters])
    return ind_selected


### PLOTTING ###

def _get_colors(K, cmap=None):
    if cmap is not None:
        cm = plt.get_cmap(cmap)
        colors = [cm(i/float(K)) for i in range(K)]
    elif K <= 10:
        colors = ['C{}'.format(i) for i in range(K)]
    elif K <= 20:
        # tab20 keeps every cluster distinct; cycling the 10 default colors would
        # give cluster i and i+10 the same color
        colors = [plt.get_cmap('tab20')(i) for i in range(K)]
    else:
        cm = plt.get_cmap('turbo')
        colors = [cm(i/float(K-1)) for i in range(K)]
    return colors

def annotate_centers(ax, centers, labels=None, colors=None, box=True):
    '''Mark and number cluster centers on ax. adjust_text pushes overlapping labels
    apart and draws a leader line back to each center, so dense clusters stay readable.
    colors (one per center) outlines each label box, tying the number to its cluster color.
    box=False draws the bare numbers with no background box.'''
    if labels is None:
        labels = range(len(centers))
    if colors is None:
        colors = ['none'] * len(centers)
    ax.scatter(centers[:, 0], centers[:, 1], c='k', s=10, edgecolors='white', linewidths=0.5, zorder=3)
    texts = [ax.text(float(c[0]), float(c[1]), str(label), ha='center', va='center',
                     fontsize=9, weight='bold', zorder=4,
                     bbox=dict(boxstyle='round,pad=0.15', fc='white', ec=color, lw=1.5, alpha=0.85)
                     if box else None)
             for c, label, color in zip(centers, labels, colors)]
    # x/y: also keep labels off the center markers themselves; expand: extra room between labels
    adjust_text(texts, x=centers[:, 0], y=centers[:, 1], ax=ax, expand=(1.5, 1.7),
                arrowprops=dict(arrowstyle='-', color='0.3', lw=0.6))

def robust_limits(x, y, include=None, q=0.5, pad=0.05):
    '''Axis limits spanning the central (100-2q)% of the points, widened to cover every
    point in include (e.g. cluster centers, so none is cut off), plus a margin.
    A few far outliers otherwise stretch the axes and squeeze the bulk into a corner.'''
    xy = np.stack([np.asarray(x), np.asarray(y)], axis=1)
    lo, hi = np.percentile(xy, q, axis=0), np.percentile(xy, 100 - q, axis=0)
    if include is not None:
        include = np.asarray(include)[:, :2]
        lo, hi = np.minimum(lo, include.min(axis=0)), np.maximum(hi, include.max(axis=0))
    margin = pad * (hi - lo)
    lo, hi = lo - margin, hi + margin
    return (lo[0], hi[0]), (lo[1], hi[1])

def _note_outside(ax, x, y, xlim, ylim):
    '''Say how many points fall outside the plotted range, so clipping is never silent.'''
    x, y = np.asarray(x), np.asarray(y)
    n_out = int(np.sum((x < xlim[0]) | (x > xlim[1]) | (y < ylim[0]) | (y > ylim[1])))
    if n_out:
        ax.text(0.99, 0.01, f'{n_out} points outside view', transform=ax.transAxes,
                ha='right', va='bottom', fontsize=8, color='0.4')

def jointplot_view(x, y, xlim=None, ylim=None, **kwargs):
    '''sns.jointplot restricted to xlim/ylim. Only in-view points are passed on, so the
    hexbin grid and the marginal histograms are binned over the view rather than over
    the outliers' full range (which makes the bins coarse).'''
    x, y = np.asarray(x), np.asarray(y)
    if xlim is None or ylim is None:
        return sns.jointplot(x=x, y=y, **kwargs)
    m = (x >= xlim[0]) & (x <= xlim[1]) & (y >= ylim[0]) & (y <= ylim[1])
    g = sns.jointplot(x=x[m], y=y[m], xlim=xlim, ylim=ylim, **kwargs)
    _note_outside(g.ax_joint, x, y, xlim, ylim)
    return g

def scatter_annotate(x, y, centers=None, centers_ind=None, annotate=True, labels=None, alpha=.1, s=1, xlim=None, ylim=None):
    fig, ax = plt.subplots()
    ax.scatter(x, y, alpha=alpha, s=s, rasterized=True)
    if xlim is not None:
        ax.set_xlim(xlim[0], xlim[1])
    if ylim is not None:
        ax.set_ylim(ylim[0], ylim[1])
    if xlim is not None and ylim is not None:
        _note_outside(ax, x, y, xlim, ylim)
    ax.set_aspect('equal')

    # plot cluster centers
    if centers_ind is not None:
        assert centers is None
        centers = np.array([[x[i],y[i]] for i in centers_ind])
    if annotate:
        assert centers is not None
        annotate_centers(ax, centers, labels, box=False)
    elif centers is not None:
        ax.scatter(centers[:,0], centers[:,1], c='k', s=10)

    return fig, ax

def scatter_annotate_hex(x, y, centers=None, centers_ind=None, annotate=True, labels=None, xlim=None, ylim=None):
    g = jointplot_view(x, y, xlim, ylim, kind='hex')

    # plot cluster centers
    if centers_ind is not None:
        assert centers is None
        centers = np.array([[x[i],y[i]] for i in centers_ind])
    if annotate:
        assert centers is not None
        annotate_centers(g.ax_joint, centers, labels)
    elif centers is not None:
        g.ax_joint.scatter(centers[:,0], centers[:,1], color='k', edgecolor='grey')
    return g

def scatter_color(x, y, c, cmap='viridis', s=1, alpha=.1, label=None, figsize=None, vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=figsize)
    assert len(x) == len(y) == len(c)
    # draw in random order: in index order the last particles (e.g. the last tomogram)
    # are always painted on top and hide the colors underneath
    order = np.random.default_rng(0).permutation(len(x))
    x, y, c = np.asarray(x)[order], np.asarray(y)[order], np.asarray(c)[order]
    sc = ax.scatter(x, y, s=s, alpha=alpha, rasterized=True, cmap=cmap, c=c, vmin=vmin, vmax=vmax)
    # build the colorbar from an opaque mappable; one built from sc inherits its alpha
    # and comes out washed out (cbar.set_alpha does not undo that)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=sc.norm, cmap=sc.cmap), ax=ax)
    if label:
        cbar.set_label(label)
    return fig, ax


def plot_by_cluster(x, y, K, labels, centers=None, centers_ind=None, annotate=False,
                    s=2, alpha=0.1, colors=None, cmap=None, figsize=None):
    fig, ax = plt.subplots(figsize=figsize)
    if type(K) is int:
        K = list(range(K))

    if colors is None:
        colors = _get_colors(len(K), cmap)

    # scatter by cluster
    for i in K:
        ii = labels == i
        x_sub = x[ii]
        y_sub = y[ii]
        plt.scatter(x_sub, y_sub, s=s, alpha=alpha, label='cluster {}'.format(i), color=colors[i], rasterized=True)

    # plot cluster centers
    if centers_ind is not None:
        assert centers is None
        centers = np.array([[x[i],y[i]] for i in centers_ind])
    if annotate:
        assert centers is not None
        annotate_centers(ax, np.asarray(centers)[K], labels=K, colors=[colors[i] for i in K])
    elif centers is not None:
        plt.scatter(centers[:,0], centers[:,1], c='k')
    return fig, ax

def plot_by_cluster_subplot(x, y, K, labels,
                            s=2, alpha=.1, colors=None, cmap=None, figsize=None):
    if type(K) is int:
        K = list(range(K))
    ncol = int(np.ceil(len(K)**.5))
    nrow = int(np.ceil(len(K)/ncol))
    fig, ax = plt.subplots(ncol, nrow, sharex=True, sharey=True, figsize=(10,10))
    if colors is None:
        colors = _get_colors(len(K), cmap)
    for i in K:
        ii = labels == i
        x_sub = x[ii]
        y_sub = y[ii]
        a = ax.ravel()[i]
        a.scatter(x_sub, y_sub, s=s, alpha=alpha, rasterized=True, color=colors[i])
        a.set_title(i)
    return fig, ax

def plot_euler(theta,phi,psi,plot_psi=True):
    sns.jointplot(x=theta,y=phi,kind='hex',
              xlim=(-180,180),
              ylim=(0,180)).set_axis_labels("theta", "phi")
    if plot_psi:
        plt.figure()
        plt.hist(psi)
        plt.xlabel('psi')

def ipy_plot_interactive_annotate(df, ind, opacity=.3):
    '''Interactive plotly widget for a cryoDRGN pandas dataframe with annotated points'''
    import plotly.graph_objs as go
    from ipywidgets import interactive
    if 'labels' in df.columns:
        text = [f'Class {k}: index {i}' for i,k in zip(df.index, df.labels)] # hovertext
    else:
        text = [f'index {i}' for i in df.index] # hovertext
    xaxis, yaxis = df.columns[0], df.columns[1]
    scatter = go.Scattergl(x=df[xaxis],
                           y=df[yaxis],
                           mode='markers',
                           text=text,
                           marker=dict(size=2,
                                       opacity=opacity,
                                       ))
    sub = df.loc[ind]
    text = [f'{k}){i}' for i,k in zip(sub.index, sub.labels)]
    scatter2 = go.Scatter(x=sub[xaxis],
                            y=sub[yaxis],
                            mode='markers+text',
                            text=text,
                            textposition="top center",
                            textfont=dict(size=9,color='black'),
                            marker=dict(size=5,color='black'))
    f = go.FigureWidget([scatter,scatter2])
    f.update_layout(xaxis_title=xaxis, yaxis_title=yaxis)

    def update_axes(xaxis, yaxis, color_by, colorscale):
        scatter = f.data[0]
        scatter.x = df[xaxis]
        scatter.y = df[yaxis]

        scatter.marker.colorscale = colorscale
        if colorscale is None:
            scatter.marker.color = None
        else:
            scatter.marker.color = df[color_by] if color_by != 'index' else df.index

        scatter2 = f.data[1]
        scatter2.x = sub[xaxis]
        scatter2.y = sub[yaxis]
        with f.batch_update(): # what is this for??
            f.layout.xaxis.title = xaxis
            f.layout.yaxis.title = yaxis

    widget = interactive(update_axes,
                    yaxis = df.select_dtypes('number').columns,
                    xaxis = df.select_dtypes('number').columns,
                    color_by = df.columns,
                    colorscale = [None,'hsv','plotly3','deep','portland','picnic','armyrose'])
    return widget, f

def ipy_plot_interactive(df, opacity=.3):
    '''Interactive plotly widget for a cryoDRGN pandas dataframe'''
    import plotly.graph_objs as go
    from ipywidgets import interactive
    if 'labels' in df.columns:
        text = [f'Class {k}: index {i}' for i,k in zip(df.index, df.labels)] # hovertext
    else:
        text = [f'index {i}' for i in df.index] # hovertext

    xaxis, yaxis = df.columns[0], df.columns[1]
    f = go.FigureWidget([go.Scattergl(x=df[xaxis],
                                  y=df[yaxis],
                                  mode='markers',
                                  text=text,
                                  marker=dict(size=2,
                                              opacity=opacity,
                                              color=np.arange(len(df)),
                                              colorscale='hsv'
                                             ))])
    scatter = f.data[0]
    N = len(df)
    f.update_layout(xaxis_title=xaxis, yaxis_title=yaxis)
    f.layout.dragmode = 'lasso'

    def update_axes(xaxis, yaxis, color_by, colorscale):
        scatter = f.data[0]
        scatter.x = df[xaxis]
        scatter.y = df[yaxis]

        scatter.marker.colorscale = colorscale
        if colorscale is None:
            scatter.marker.color = None
        else:
            scatter.marker.color = df[color_by] if color_by != 'index' else df.index
        with f.batch_update(): # what is this for??
            f.layout.xaxis.title = xaxis
            f.layout.yaxis.title = yaxis

    widget = interactive(update_axes,
                         yaxis=df.select_dtypes('number').columns,
                         xaxis=df.select_dtypes('number').columns,
                         color_by = df.columns,
                         colorscale = [None,'hsv','plotly3','deep','portland','picnic','armyrose'])

    t = go.FigureWidget([go.Table(
                        header=dict(values=['index']),
                        cells=dict(values=[df.index]),
                        )])

    def selection_fn(trace, points, selector):
        t.data[0].cells.values = [df.loc[points.point_inds].index]

    scatter.on_selection(selection_fn)
    return widget, f, t

def plot_projections(imgs, labels=None):
    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(10,10))
    axes = axes.ravel()
    for i in range(min(len(imgs),9)):
        axes[i].imshow(imgs[i], cmap='Greys_r')
        axes[i].axis('off')
        if labels is not None:
            axes[i].set_title(labels[i])
    return fig, axes

def gen_volumes(weights, config, zfile, outdir, cuda=None,
                Apix=None, flip=False, downsample=None):
    '''Call OPUS-ET eval_vol to generate volumes at specified z values
    Input:
        weights (str): Path to model weights .pkl
        config (str): Path to config.pkl
        zfile (str): Path to .txt file of z values
        outdir (str): Path to output directory for volumes,
        cuda (int or None): Specify cuda device
        Apix (float or None): Apix of output volume
        flip (bool): Flag to flip chirality of output volumes
        downsample (int or None): Generate volumes at this box size
    '''
    cmd = [sys.executable, '-m', 'cryodrgn.commands.eval_vol', '--load', weights,
           '--config', config, '--zfile', zfile, '-o', outdir]
    if Apix is not None:
        cmd.extend(['--Apix', str(Apix)])
    if flip:
        cmd.append('--flip')
    if downsample is not None:
        cmd.extend(['-d', str(downsample)])
    env = os.environ.copy()
    if cuda is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(cuda)
    log(f'Running command:\n{cmd}')
    return subprocess.check_call(cmd, env=env)

def load_dataframe(z=None, pc=None, euler=None, trans=None, labels=None, tsne=None, umap=None, **kwargs):
    '''Load results into a pandas dataframe for downstream analysis'''
    data = {}
    if umap is not None:
        data['UMAP1'] = umap[:,0]
        data['UMAP2'] = umap[:,1]
    if tsne is not None:
        data['TSNE1'] = tsne[:,0]
        data['TSNE2'] = tsne[:,1]
    if pc is not None:
        zD = pc.shape[1]
        for i in range(zD):
            data[f'PC{i+1}'] = pc[:,i]
    if labels is not None:
        data['labels'] = labels
    if euler is not None:
        data['theta'] = euler[:,0]
        data['phi'] = euler[:,1]
        data['psi'] = euler[:,2]
    if trans is not None:
        data['tx'] = trans[:,0]
        data['ty'] = trans[:,1]
    if z is not None:
        zD = z.shape[1]
        for i in range(zD):
            data[f'z{i}'] = z[:,i]
    for kk,vv in kwargs.items():
        data[kk] = vv
    df = pd.DataFrame(data=data)
    df['index'] = df.index
    return df


