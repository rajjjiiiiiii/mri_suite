__all__ = [
    "QIBAParameters",
    "generate_qiba_truth",
    "compare_output",
]

import os
from itertools import product

import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

from mri_suite.dce.util import downsample_by_ten


class QIBAParameters:
    """
    Class for storing QIBA parameters
    """

    def __init__(self, version="4"):
        self.version = version
        if version == "4":
            self.Model = "Extended"
            self.FlipAngle = 25
            self.TR = 5 / 1000
            self.FrameDuration = 0.5
            self.T1Tissue = 1.0
            self.T1Blood = 1.44
            self.Relaxivity = 4.5
            self.Hematocrit = 0.45
            self.SliceTissue = slice(0, 180)
            self.SliceBlood = slice(180, 200)
            # True parameter values
            self.ParameterValues = {
                "Kt": np.array([0, 0.01, 0.02, 0.05, 0.1, 0.2]),
                "ve": np.array([0.1, 0.2, 0.5]),
                "vp": np.array([0.001, 0.005, 0.01, 0.02, 0.05, 0.1]),
            }
        elif version == "6":
            # QIBA_v06 Data
            # Standard Tofts-Kermode model
            self.Model = "Standard"
            self.FlipAngle = 30
            self.TR = 5 / 1000
            self.FrameDuration = 0.5
            self.T1Tissue = 1.0
            self.T1Blood = 1.44
            self.Relaxivity = 4.5
            self.Hematocrit = 0.45
            self.SliceTissue = slice(10, 70)
            self.SliceBlood = slice(70, 80)
            self.ParameterValues = {
                "Kt": np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.35]),
                "ve": np.array([0.01, 0.05, 0.1, 0.2, 0.5]),
            }
        elif version == "7":
            # QIBA_v7 Data
            # Standard Tofts-Kermode model
            self.Model = "Standard"
            self.FlipAngle = 30
            self.TR = 5 / 1000
            self.FrameDuration = 0.5
            self.T1Tissue = 1.0
            self.T1Blood = 1.44
            self.Relaxivity = 4.5
            self.Hematocrit = 0.45
            self.SliceTissue = slice(10, 70)
            self.SliceBlood = slice(70, 80)
            self.ParameterValues = {
                "Kt": np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.35]),
                "ve": np.array([0.01, 0.05, 0.1, 0.2, 0.5]),
            }
        elif version == "9":
            self.Model = "Standard"
            self.FlipAngle = 30
            self.TR = 5 / 1000
            self.FrameDuration = 6
            self.T1Tissue = 1.0
            self.T1Blood = 1.44
            self.Relaxivity = 4.5
            self.Hematocrit = 0.45
            self.SliceTissue = slice(10, 70)
            self.SliceBlood = slice(70, 80)
            self.ParameterValues = {
                "Kt": np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.35]),
                "ve": np.array([0.01, 0.05, 0.1, 0.2, 0.5]),
            }
        return


# class QIBAOutput:
#    '''
#    Convenience class for analyzing QIBA outputs
#    '''
#    def __init__(self, truths, fits, data, params):
#        '''
#        Parameters
#        ----------
#        truths : dict
#            dict of true parameter maps
#        fits : dict
#            dict of fitted parameter maps
#        '''
#        self.TrueParameters = truths
#        self.FittedParameters = fits
#        self.Data = data
#        self.params = params
#        return
#
#    def compare_output(self, outdir, **kwargs):
#        '''
#        Generate figures comparing fitted parameter maps to true parameter maps
#
#        Parameters
#        ----------
#        outdir : str
#            Path to output directory
#        '''
#        compare_output(
#            self.FittedParameters,
#            self.TrueParameters,
#            outdir,
#            **kwargs,
#        )
#        return
#
#    def save(self, outfile):
#        '''
#        Save fitted parameters to disk
#
#        Parameters
#        ----------
#        outfile : str
#            Path to output file
#        '''
#        with open(outfile, 'wb') as f:
#            pickle.dump(self, f)
#        return
#
#    def plot(self, index, plot_raw=True, plot_fit=True, plot_true=False, plot_aif=False, ax=None):
#        '''
#        Plot a particular fitted curve
#
#        Parameters
#        ----------
#        index : list, array, dict
#            If list or array, the elements of idx will be used to slice the
#            input arrays. If dict, the keys must match the parameter names and
#            the values must be the specific parameter values at which to plot.
#        '''
#        if type(index) == dict:
#            check_keys = [x not in self.TrueParameters for x in index.keys()]
#            if any(check_keys):
#                raise KeyError('{} is not a recognized parameter!'.format(check_keys[0]))
#            # Find out the index to slice at
#            key = list(index.keys())[0]
#            mask = np.tile(True, self.TrueParameters[key].shape)
#            for key, val in index.items():
#                mask = np.logical_and(mask, np.isclose(self.TrueParameters[key], val))
#            x, y = np.where(mask)
#            if len(x) == 0:
#                raise ValueError('No matching values found')
#            elif len(x) > 1:
#                print('Multiple matching values found!')
#            idx = (x[0], y[0])
#        else:
#            idx = index
#
#        x = self.Data['t']
#        y_aif = self.Data['Cp']
#        y_raw = self.Data['Ct'][idx[0], idx[1], :].squeeze()
#
#        # Plot
#        if ax is None:
#            fig, ax = plt.subplots(figsize=(9,6))
#            fig.patch.set_alpha(0)
#        else:
#            fig = ax.get_figure()
#        names = []
#        if plot_raw:
#            ax.plot(x, y_raw, lw=3)
#            names.append('Input')
#        if plot_fit:
#            fit_params = {x:self.FittedParameters[x][idx[0], idx[1]] for x in self.FittedParameters.keys()}
#            fit_params['Kt'] = fit_params['Kt'] / 60
#            y_fit = self.params.model.eval(
#                t=self.Data['t'],
#                Cp=self.Data['Cp'],
#                **fit_params,
#            )
#            ax.plot(x, y_fit, lw=3)
#            names.append('Fit')
#        if plot_true:
#            true_params = {x:self.TrueParameters[x][idx[0], idx[1]] for x in self.TrueParameters.keys()}
#            true_params['Kt'] = true_params['Kt'] / 60
#            y_true = self.params.model.eval(
#                t=self.Data['t'],
#                Cp=self.Data['Cp'],
#                **true_params,
#            )
#            ax.plot(x, y_true, lw=3)
#            names.append('Truth')
#        if plot_aif:
#            ax.plot(x, y_aif, lw=3)
#            names.append('IDIF')
#        ax.legend(names)
#        return fig, ax
#
#    def plot_all(self, plot_raw=True, plot_fit=True, plot_true=False, plot_aif=False, outname=None, ax=None, close=False):
#        '''
#        Plot all input curves together on a grid
#
#        Parameters
#        ----------
#        plot_raw : bool
#            If True, will plot the raw (input) data
#        plot_fit : bool
#            If True, will plot fitted data (derived using fitted parameters)
#        plot_true : bool
#            If True, will plot the true curve (derived using true parameters)
#        plot_aif : bool
#            If True, will plot the arterial input function
#        outname : str, optional
#            If provided, will write the image to the output file
#        ax : ndarray, optional
#            If provided, will append the plots to the provided ndarray of Axes objects
#        close : bool, optional
#            If True, will close the Figure object and return nothing. Otherwise, returns the Figure
#            and Axes.
#
#        Notes
#        -----
#        This is only currently implemented for Standards Tofts-Kermode data.
#        You will need to modify this function for Extended Tofts-Kety data.
#        '''
#        if 'vp' in self.FittedParameters:
#            raise RuntimeError('This function is not implemented for the Extended Tofts-Kety model')
#
#        if ax is not None:
#            fig = ax[0,0].get_figure()
#            nrows, ncols = ax.shape
#        else:
#            fsize = (9, 6)
#            nrows, ncols = self.FittedParameters['Kt'].shape
#            fig, ax = plt.subplots(
#                nrows=nrows,
#                ncols=ncols,
#                figsize=(fsize[0] * nrows, fsize[1] * ncols),
#            )
#            fig.patch.set_alpha(0)
#        for i in range(nrows):
#            for j in range(ncols):
#                self.plot(
#                    (i,j),
#                    plot_raw=plot_raw,
#                    plot_fit=plot_fit,
#                    plot_true=plot_true,
#                    plot_aif=plot_aif,
#                    ax=ax[i,j],
#                )
#                ax[i,j].set_xticks([])
#                #ax[i,j].set_yticks([])
#                ax[i,j].get_legend().set_visible(False)
#                if j == 0:
#                    ax[i,j].set_ylabel(
#                        'Ktrans = {:g}'.format(self.TrueParameters['Kt'][i,j]),
#                        fontsize=36,
#                    )
#                if i == (nrows-1):
#                    ax[i,j].set_xlabel(
#                        've = {:g}'.format(self.TrueParameters['ve'][i,j]),
#                        fontsize=36,
#                    )
#        if outname is not None:
#            fig.savefig(
#                outname,
#                bbox_inches='tight',
#                dpi=150,
#            )
#        if not close:
#            return fig, ax
#        else:
#            plt.close(fig)
#            return
#
def generate_qiba_truth(Kt=[], ve=[], vp=[], average=True):
    """
    Generate true parameter maps for QIBA data

    Parameters
    ----------
    Kt : list, array
        Vector of Ktrans values
    ve : list, array
        Vector of ve values
    vp : list, array, optional
        Vector of vp values (if running Extended Tofts-Kety model)
    """

    if len(vp) == 0:
        odims = (len(ve) * 10, len(Kt) * 10)
        Kt_map = np.repeat(Kt, np.prod(odims) / len(Kt)).reshape(odims[::-1])
        ve_map = np.repeat(ve, np.prod(odims) / len(ve)).reshape(odims).T
        if average:
            Kt_map = downsample_by_ten(Kt_map)
            ve_map = downsample_by_ten(ve_map)
        return Kt_map, ve_map
    else:
        odims = (len(Kt) * 10, len(ve) * len(vp) * 10)
        Kt_map = np.zeros(odims)
        ve_map = np.zeros(odims)
        vp_map = np.zeros(odims)
        coord_iter = product(range(0, odims[1], 10), range(0, odims[0], 10))
        param_iter = product(vp, ve, Kt)
        for coord, param in zip(coord_iter, param_iter):
            y, x = coord
            vp, ve, ktrans = param
            Kt_map[x : (x + 10), y : (y + 10)] = ktrans
            ve_map[x : (x + 10), y : (y + 10)] = ve
            vp_map[x : (x + 10), y : (y + 10)] = vp
        if average:
            Kt_map = downsample_by_ten(Kt_map)
            ve_map = downsample_by_ten(ve_map)
            vp_map = downsample_by_ten(vp_map)
        return Kt_map.T, ve_map.T, vp_map.T


def compare_output(maps_fit, maps_truth, outdir, scales=None, out_stem=None):
    """
    Compare output parameters against ground truth

    Parameters
    ----------
    maps_fit : dict
        dict of fitted parameter maps
    maps_truth : dict
        dict of true parameter maps
    outdir : str
        Path to output directory where plots, figures, etc. will be stored
    scales : dict, optional
        ylimits to use when displaying fitted parameter maps
    out_stem : str, optional
        Prefix to use in all output filenames

    Returns
    -------
    None
    """
    import matplotlib.pyplot as plt  # deferred: heavy, only needed for plotting
    from matplotlib.colors import (
        LinearSegmentedColormap,  # deferred: heavy, only needed for plotting
    )

    cmap_err = LinearSegmentedColormap.from_list(
        "inverror",
        [(62 / 255, 115 / 255, 147 / 255), (1, 1, 1), (156 / 255, 41 / 255, 83 / 255)],
        N=256,
    )
    # Check inputs
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    if out_stem is None:
        out_stem = "Output"

    nparams = len(maps_fit)
    if nparams == 2:
        params = ["Kt", "ve"]
    elif nparams == 3:
        params = ["Kt", "ve", "vp"]

    # 1. Plots of calculated and ground truth maps separately
    for map_type, maps in zip(["Fitted", "True"], [maps_fit, maps_truth]):
        fig, ax = plt.subplots(nrows=1, ncols=nparams, figsize=(6 * nparams, 6))
        fig.patch.set_alpha(0)
        for i, param in enumerate(params):
            im = maps[param]
            if scales is not None and param in scales:
                vmin, vmax = scales[param]
            else:
                vmin, vmax = None, None
            h = ax[i].imshow(im, cmap="viridis", vmin=vmin, vmax=vmax)
            divider = make_axes_locatable(ax[i])
            cax = divider.append_axes("right", size="5%", pad=0.1)
            plt.colorbar(h, cax=cax)
            ax[i].set_title(param)
            ax[i].set_xticks([])
            ax[i].set_yticks([])
        # Save
        fig.suptitle(f"{map_type} Parameter Maps")
        out_file = os.path.join(outdir, f"{out_stem}-{map_type}Params.png")
        fig.savefig(
            out_file,
            bbox_inches="tight",
            dpi=150,
        )
        plt.close(fig)

    # 2. Plot error
    fig, ax = plt.subplots(nrows=1, ncols=nparams, figsize=(6 * nparams, 6))
    fig.patch.set_alpha(0)
    maps_error = {}
    for i, param in enumerate(params):
        maps_error[param] = (maps_fit[param] - maps_truth[param]) / maps_truth[param] * 100
        im = maps_error[param]
        im[np.isnan(im)] = 0
        lim = np.max(np.abs((np.min(im), np.max(im))))
        h = ax[i].imshow(im, cmap=cmap_err, vmin=-lim, vmax=lim)
        divider = make_axes_locatable(ax[i])
        cax = divider.append_axes("right", size="5%", pad=0.1)
        plt.colorbar(h, cax=cax)
        ax[i].set_title(f"% error in {param}")
        ax[i].set_xticks([])
        ax[i].set_yticks([])
    # Save
    out_file = os.path.join(outdir, f"{out_stem}-RelativeError.png")
    fig.savefig(
        out_file,
        bbox_inches="tight",
        dpi=150,
    )
    plt.close(fig)
    return
