"""
Rates and detection-probability wrappers for All-Sirens analyses.

This module provides:
1. EM counterpart detection-probability wrappers
   for GRB and kilonova observations, including
   Vera C. Rubin follow-up strategies.
2. CBC merger-rate models for bright and dark
   standard sirens, incorporating EM selection effects.

Detection probabilities are provided through
objects (pdet_GRB, pdet_KN) built with BrightKit (https://baltig.infn.it/gravitysirens/brightkit).

Note: BrightKit must be installed to create those objects.
See how to install BrightKit in the README: https://baltig.infn.it/gravitysirens/brightkit/-/blob/main/README.md?ref_type=heads
"""

from .cupy_pal import get_module_array, np
from .conversions import detector2source, detector2source_jacobian


# ===========================================================================
# Shared constants
# ===========================================================================

# Extra posterior parameters needed by the Rubin follow-up simulation.
# Conventions follow GWEvent in BrightKit: ra/dec in radians, omega_90 in deg^2, t_c_utc as
# an ISO UTC string ("YYYY-MM-DDTHH:MM:SS.sss") or as a UTC day fraction in [0, 1).
VR_PE_EXTRAS = ['ra', 'dec', 'omega_90', 'snr', 't_c_utc']

# Position of each strategy in the tuple returned by the *_VR wrappers.
STRATEGIES = {'det_1ep': 0, 'det_2ep': 1}

# Probabilities are clipped to this value before taking the log, so that impossible
# events get a very small finite weight instead of -inf.
_PROB_FLOOR = 1e-300


# ===========================================================================
# PART 1 - EM counterpart detection probabilities (GRB and kilonova)
# ===========================================================================

# ---------------------------------------------------------------------------
# Scalar wrappers (simple-threshold criteria)
# ---------------------------------------------------------------------------

class pdet_GRB_and_KN(object):
    """P(GRB detected AND KN detected)."""
    def __init__(self, pdet_GRB, pdet_KN):
        self.pdet_GRB = pdet_GRB
        self.pdet_KN = pdet_KN
        self.event_parameters = ['mass_1_source', 'mass_2_source', 'cos_theta_jn', 'chi_1', 'redshift']

    def update_cosmology(self, cosmology_wrapper):
        self.pdet_GRB.update_cosmology(cosmology_wrapper=cosmology_wrapper)
        self.pdet_KN.update_cosmology(cosmology_wrapper=cosmology_wrapper)

    def __call__(self, mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift):
        return (self.pdet_GRB(mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift)
                * self.pdet_KN(mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift))


class pdet_only_KN(object):
    """P(GRB missed AND KN detected)."""
    def __init__(self, pdet_GRB, pdet_KN):
        self.pdet_GRB = pdet_GRB
        self.pdet_KN = pdet_KN
        self.event_parameters = ['mass_1_source', 'mass_2_source', 'cos_theta_jn', 'chi_1', 'redshift']

    def update_cosmology(self, cosmology_wrapper):
        self.pdet_GRB.update_cosmology(cosmology_wrapper=cosmology_wrapper)
        self.pdet_KN.update_cosmology(cosmology_wrapper=cosmology_wrapper)

    def __call__(self, mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift):
        return ((1 - self.pdet_GRB(mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift))
                * self.pdet_KN(mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift))


class pdet_only_GRB(object):
    """P(GRB detected AND KN missed)."""
    def __init__(self, pdet_GRB, pdet_KN):
        self.pdet_GRB = pdet_GRB
        self.pdet_KN = pdet_KN
        self.event_parameters = ['mass_1_source', 'mass_2_source', 'cos_theta_jn', 'chi_1', 'redshift']

    def update_cosmology(self, cosmology_wrapper):
        self.pdet_GRB.update_cosmology(cosmology_wrapper=cosmology_wrapper)
        self.pdet_KN.update_cosmology(cosmology_wrapper=cosmology_wrapper)

    def __call__(self, mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift):
        return (self.pdet_GRB(mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift)
                * (1 - self.pdet_KN(mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift)))


class pmiss_GRB_and_KN(object):
    """P(GRB missed AND KN missed)."""
    def __init__(self, pdet_GRB, pdet_KN):
        self.pdet_GRB = pdet_GRB
        self.pdet_KN = pdet_KN
        self.event_parameters = ['mass_1_source', 'mass_2_source', 'cos_theta_jn', 'chi_1', 'redshift']

    def update_cosmology(self, cosmology_wrapper):
        self.pdet_GRB.update_cosmology(cosmology_wrapper=cosmology_wrapper)
        self.pdet_KN.update_cosmology(cosmology_wrapper=cosmology_wrapper)

    def __call__(self, mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift):
        return ((1 - self.pdet_GRB(mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift))
                * (1 - self.pdet_KN(mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift)))


# ---------------------------------------------------------------------------
# Vera Rubin Observatory wrappers (det_1ep and det_2ep)
# ---------------------------------------------------------------------------

VR_PARAMS = ['mass_1_source', 'mass_2_source', 'cos_theta_jn', 'chi_1', 'redshift'] + VR_PE_EXTRAS


def _kn_vr(pdet_KN, mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift,
           ra, dec, omega_90, snr, t_c_utc, shape):
    """Rubin (det_1ep, det_2ep) from KNdetector.pdet_rubin, as floats of the given `shape`."""
    ep1, ep2 = pdet_KN.pdet_rubin(
        m1=mass_1_source, m2=mass_2_source, chi_1=chi_1, cosiota=cos_theta_jn,
        z=redshift, ra_rad=ra, dec_rad=dec, omega_90_deg2=omega_90,
        snr=snr, t_c_utc_arr=t_c_utc)
    return ep1.astype(float).reshape(shape), ep2.astype(float).reshape(shape)


class pdet_GRB_and_KN_VR(object):
    """P(GRB detected AND KN detected by Vera Rubin), for the two Rubin strategies."""
    is_vr_wrapper = True

    def __init__(self, pdet_GRB, pdet_KN):
        self.pdet_GRB = pdet_GRB
        self.pdet_KN = pdet_KN
        self.event_parameters = VR_PARAMS

    def update_cosmology(self, cosmology_wrapper):
        self.pdet_GRB.update_cosmology(cosmology_wrapper=cosmology_wrapper)
        self.pdet_KN.update_cosmology(cosmology_wrapper=cosmology_wrapper)

    def __call__(self, mass_1_source, mass_2_source, chi_1, cos_theta_jn,
                 redshift, ra, dec, omega_90, snr, t_c_utc):
        grb = np.asarray(self.pdet_GRB(mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift), dtype=float)
        kn1, kn2 = _kn_vr(self.pdet_KN, mass_1_source, mass_2_source, chi_1, cos_theta_jn,
                          redshift, ra, dec, omega_90, snr, t_c_utc, grb.shape)
        return grb * kn1, grb * kn2


class pdet_only_KN_VR(object):
    """P(GRB missed AND KN detected by Vera Rubin), for the two Rubin strategies."""
    is_vr_wrapper = True

    def __init__(self, pdet_GRB, pdet_KN):
        self.pdet_GRB = pdet_GRB
        self.pdet_KN = pdet_KN
        self.event_parameters = VR_PARAMS

    def update_cosmology(self, cosmology_wrapper):
        self.pdet_GRB.update_cosmology(cosmology_wrapper=cosmology_wrapper)
        self.pdet_KN.update_cosmology(cosmology_wrapper=cosmology_wrapper)

    def __call__(self, mass_1_source, mass_2_source, chi_1, cos_theta_jn,
                 redshift, ra, dec, omega_90, snr, t_c_utc):
        grb = np.asarray(self.pdet_GRB(mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift), dtype=float)
        kn1, kn2 = _kn_vr(self.pdet_KN, mass_1_source, mass_2_source, chi_1, cos_theta_jn,
                          redshift, ra, dec, omega_90, snr, t_c_utc, grb.shape)
        return (1 - grb) * kn1, (1 - grb) * kn2


class pdet_only_GRB_VR(object):
    """P(GRB detected AND KN missed by Vera Rubin), for the two Rubin strategies."""
    is_vr_wrapper = True

    def __init__(self, pdet_GRB, pdet_KN):
        self.pdet_GRB = pdet_GRB
        self.pdet_KN = pdet_KN
        self.event_parameters = VR_PARAMS

    def update_cosmology(self, cosmology_wrapper):
        self.pdet_GRB.update_cosmology(cosmology_wrapper=cosmology_wrapper)
        self.pdet_KN.update_cosmology(cosmology_wrapper=cosmology_wrapper)

    def __call__(self, mass_1_source, mass_2_source, chi_1, cos_theta_jn,
                 redshift, ra, dec, omega_90, snr, t_c_utc):
        grb = np.asarray(self.pdet_GRB(mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift), dtype=float)
        kn1, kn2 = _kn_vr(self.pdet_KN, mass_1_source, mass_2_source, chi_1, cos_theta_jn,
                          redshift, ra, dec, omega_90, snr, t_c_utc, grb.shape)
        return grb * (1 - kn1), grb * (1 - kn2)


class pmiss_GRB_and_KN_VR(object):
    """P(GRB missed AND KN missed by Vera Rubin), for the two Rubin strategies."""
    is_vr_wrapper = True

    def __init__(self, pdet_GRB, pdet_KN):
        self.pdet_GRB = pdet_GRB
        self.pdet_KN = pdet_KN
        self.event_parameters = VR_PARAMS

    def update_cosmology(self, cosmology_wrapper):
        self.pdet_GRB.update_cosmology(cosmology_wrapper=cosmology_wrapper)
        self.pdet_KN.update_cosmology(cosmology_wrapper=cosmology_wrapper)

    def __call__(self, mass_1_source, mass_2_source, chi_1, cos_theta_jn,
                 redshift, ra, dec, omega_90, snr, t_c_utc):
        grb = np.asarray(self.pdet_GRB(mass_1_source, mass_2_source, chi_1, cos_theta_jn, redshift), dtype=float)
        kn1, kn2 = _kn_vr(self.pdet_KN, mass_1_source, mass_2_source, chi_1, cos_theta_jn,
                          redshift, ra, dec, omega_90, snr, t_c_utc, grb.shape)
        return (1 - grb) * (1 - kn1), (1 - grb) * (1 - kn2)


# ---------------------------------------------------------------------------
# Adapter: non-VR wrapper inside a VR analysis
# ---------------------------------------------------------------------------

class NonVRPdetWrapper(object):
    """
    Adapter that makes a non-VR pdet/pmiss wrapper (e.g. pdet_only_GRB from this module)
    usable in a VR analysis: it sets is_vr_wrapper = False and strips the VR-only keys
    (ra, dec, omega_90, snr, t_c_utc) before calling the base wrapper.
    """
    is_vr_wrapper = False

    # VR-specific keys that base wrappers do not accept
    VR_EXTRAS = set(VR_PE_EXTRAS)

    def __init__(self, base_wrapper):
        self._w = base_wrapper
        # expose event_parameters if the base wrapper has them
        if hasattr(base_wrapper, 'event_parameters'):
            self.event_parameters = base_wrapper.event_parameters

    def update_cosmology(self, cw):
        """No-op: base wrappers don't need external cosmology updates."""
        if hasattr(self._w, 'update_cosmology'):
            self._w.update_cosmology(cw)

    def __call__(self, **kwargs):
        # Strip VR-only keys before forwarding
        base_kwargs = {k: v for k, v in kwargs.items()
                       if k not in self.VR_EXTRAS}
        return self._w(**base_kwargs)


# ===========================================================================
# PART 2 - CBC rate models for bright and dark sirens
# ===========================================================================

class CBC_rate_bright_and_dark_sirens(object):
    def __init__(self,cosmology_wrapper,mass_wrapper,rate_wrapper, scale_free=False):
        
        self.cw = cosmology_wrapper
        self.mw = mass_wrapper
        self.rw = rate_wrapper
        self.pdet_EM = None # set by the likelihood at run time
        self.scale_free = scale_free
        
        if scale_free:
            self.population_parameters =  self.cw.population_parameters+self.mw.population_parameters+self.rw.population_parameters
        else:
            self.population_parameters =  self.cw.population_parameters+self.mw.population_parameters+self.rw.population_parameters + ['R0']
            
        self.PEs_parameters_dark = ['mass_1', 'mass_2', 'luminosity_distance','chi_1','cos_theta_jn']
        self.PEs_parameters_bright = ['mass_1', 'mass_2', 'luminosity_distance','chi_1','cos_theta_jn','z_EM']
        self.injections_parameters = ['mass_1', 'mass_2', 'luminosity_distance']
            
    def update(self,**kwargs):
        '''
        This method updates the population models encoded in the wrapper. 
        
        Parameters
        ----------
        kwargs: flags
            The kwargs passed should be the population parameters given in self.population_parameters
        '''
        self.cw.update(**{key: kwargs[key] for key in self.cw.population_parameters})
        self.mw.update(**{key: kwargs[key] for key in self.mw.population_parameters})
        self.rw.update(**{key: kwargs[key] for key in self.rw.population_parameters})
                    
        if not self.scale_free:
            self.R0 = kwargs['R0']
        
    def _check_pdet_EM(self):
        '''
        pdet_EM is set by the likelihood. This class works with scalar wrappers only.
        '''
        if self.pdet_EM is None:
            raise ValueError("pdet_EM is not set: it must be an EM wrapper of this module provided by the likelihood.")
        if getattr(self.pdet_EM, 'is_vr_wrapper', False):
            raise ValueError("A *_VR wrapper was passed: use CBC_rate_bright_and_dark_sirens_VR instead.")

    def log_rate_PE_dark(self,prior,**kwargs):
        '''
        This method calculates the weights (CBC merger rate per year at detector) for the posterior samples.
        
        Parameters
        ----------
        prior: array
            Prior written in terms of the variables identified by self.event_parameters
        kwargs: flags
            The kwargs are identified by self.event_parameters. Note that if the prior is scale-free, the overall normalization will not be included.
        '''
        xp = get_module_array(prior)
        
        ms1, ms2, z = detector2source(kwargs['mass_1'],kwargs['mass_2'],kwargs['luminosity_distance'],self.cw.cosmology) 
        log_dVc_dz=xp.log(self.cw.cosmology.dVc_by_dzdOmega_at_z(z)*4*xp.pi)
        
        # Spin 0.4 is hardcoded according to the simulation we are currently doing
        self._check_pdet_EM()
        addon = self.pdet_EM(mass_1_source=ms1, mass_2_source=ms2, chi_1=kwargs['chi_1'],
                             cos_theta_jn=kwargs['cos_theta_jn'], redshift=z)

        # Sum over posterior samples in Eq. 1.1 on the icarogw2.0 document
        log_weights=self.mw.log_pdf(ms1,ms2)+self.rw.rate.log_evaluate(z)+log_dVc_dz \
        -xp.log(prior)-xp.log(detector2source_jacobian(z,self.cw.cosmology))-xp.log1p(z) \
        + xp.log(addon) # Added EM modelling
        
        if not self.scale_free:
            log_out = log_weights + xp.log(self.R0)
        else:
            log_out = log_weights
            
        return log_out
    
    def log_rate_PE_bright(self,prior,**kwargs):
        '''
        This method calculates the weights (CBC merger rate per year at detector) for the posterior samples.
        NOTE: THE PROVIDED PEs must be matrices with N_ev X N_pos
        
        Parameters
        ----------
        prior: array
            Prior written in terms of the variables identified by self.event_parameters
        kwargs: flags
            The kwargs are identified by self.event_parameters. Note that if the prior is scale-free, the overall normalization will not be included.
        '''
        xp = get_module_array(prior)
        z = kwargs['z_EM']
        ms1, ms2 = kwargs['mass_1']/(1+z), kwargs['mass_2']/(1+z) # Source mass
    
        log_GW_dl_posterior = []
        fake_cosiota_matrix = []
        for i in range(kwargs['luminosity_distance'].shape[0]):
            # Restrict the integral for cosiota samples
            dlgw = self.cw.cosmology.z2dl(kwargs['z_EM'][i,:])

            idx_dlgw = np.where((kwargs['luminosity_distance'][i,:]>=dlgw.min()) & 
                                (kwargs['luminosity_distance'][i,:]<=dlgw.max()))[0]
            
            if idx_dlgw.shape[0]==0:
                log_GW_dl_posterior.append(-np.inf*xp.ones_like(kwargs['cos_theta_jn'][i,:]))
                # Saves the original PEs
                fake_cosiota_matrix.append(kwargs['cos_theta_jn'][i,:])
                continue

            # Resamples cosiota uniform in the GW likelihood volume
            fake_cosiota = np.random.uniform(kwargs['cos_theta_jn'][i,idx_dlgw].min(), kwargs['cos_theta_jn'][i,idx_dlgw].max(), 
                                             size=kwargs['cos_theta_jn'][i,:].shape[0])

            fake_cosiota_matrix.append(fake_cosiota)
            weig_ap =self.kde_dl_fits[i](xp.column_stack((dlgw,fake_cosiota)))

            log_GW_dl_posterior.append(weig_ap)

        # Matrix of distance likelihood evaulations for N_bright x N_PEs
        log_GW_dl_posterior = xp.vstack(log_GW_dl_posterior)
        fake_cosiota_matrix = xp.vstack(fake_cosiota_matrix)

        self._check_pdet_EM()
        has_EM_emission = self.pdet_EM(mass_1_source=ms1, mass_2_source=ms2, chi_1=kwargs['chi_1'],
                                       cos_theta_jn=fake_cosiota_matrix, redshift=kwargs['z_EM'])

        log_dVc_dz=xp.log(self.cw.cosmology.dVc_by_dzdOmega_at_z(z)*4*xp.pi)
        
        # Sum over posterior samples in Eq. 1.1 on the icarogw2.0 document. The 3*xp.log1p(z) includes jacobian from masses
        log_weights=(self.mw.log_pdf(ms1,ms2)+self.rw.rate.log_evaluate(z)+log_dVc_dz 
        -xp.log(prior)-3*xp.log1p(z)
        + xp.log(has_EM_emission) + log_GW_dl_posterior - 2*xp.log(self.cw.cosmology.z2dl(kwargs['z_EM']))) 
        # SM - I am unsure by the last term as it should be included in priors
        # Added EM modelling, last term removes d2 prior on PEs

        if not self.scale_free:
            log_out = log_weights + xp.log(self.R0)
        else:
            log_out = log_weights
            
        return log_out

    def log_rate_injections(self,prior,**kwargs):
        '''
        This method calculates the weights (CBC merger rate per year at detector) for the injections.
        
        Parameters
        ----------
        prior: array
            Prior written in terms of the variables identified by self.event_parameters
        kwargs: flags
            The kwargs are identified by self.event_parameters. Note that if the prior is scale-free, the overall normalization will not be included.
        '''
        xp = get_module_array(prior)
        
        ms1, ms2, z = detector2source(kwargs['mass_1'],kwargs['mass_2'],kwargs['luminosity_distance'],self.cw.cosmology) 
        log_dVc_dz=xp.log(self.cw.cosmology.dVc_by_dzdOmega_at_z(z)*4*xp.pi)
        
        # Sum over posterior samples in Eq. 1.1 on the icarogw2.0 document
        log_weights=self.mw.log_pdf(ms1,ms2)+self.rw.rate.log_evaluate(z)+log_dVc_dz-xp.log(prior)-xp.log(detector2source_jacobian(z,self.cw.cosmology))-xp.log1p(z)
        
        if not self.scale_free:
            log_out = log_weights + xp.log(self.R0)
        else:
            log_out = log_weights
            
        return log_out


class CBC_rate_bright_and_dark_sirens_VR(object):
    """CBC rate model for bright and dark sirens with Vera Rubin KN detection.

    Same as CBC_rate_bright_and_dark_sirens, but the EM factor comes from the ``*_VR`` wrappers
    of this module, using the Rubin strategy chosen with ``strategy``.

    Parameters
    ----------
    cosmology_wrapper, mass_wrapper, rate_wrapper : icarogw wrappers
    scale_free : bool
        If True, the overall rate normalization R0 is not included.
    strategy : {'det_1ep', 'det_2ep'}
        * ``'det_1ep'``: detected in both g and i bands in at least one epoch;
        * ``'det_2ep'``: detected in both bands in epoch 1 and at least in the i band in epoch 2 (a subset of ``det_1ep``).
    """
    def __init__(self,cosmology_wrapper,mass_wrapper,rate_wrapper,
                 scale_free=False, strategy='det_1ep'):
        
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {sorted(STRATEGIES)}, got {strategy!r}")

        self.cw = cosmology_wrapper
        self.mw = mass_wrapper
        self.rw = rate_wrapper
        self.pdet_EM = None # set by the likelihood at run time
        self.scale_free = scale_free
        self.strategy = strategy
        
        if scale_free:
            self.population_parameters =  self.cw.population_parameters+self.mw.population_parameters+self.rw.population_parameters
        else:
            self.population_parameters =  self.cw.population_parameters+self.mw.population_parameters+self.rw.population_parameters + ['R0']
            
        self.PEs_parameters_dark = ['mass_1', 'mass_2', 'luminosity_distance','chi_1','cos_theta_jn'] + VR_PE_EXTRAS
        self.PEs_parameters_bright = ['mass_1', 'mass_2', 'luminosity_distance','chi_1','cos_theta_jn','z_EM'] + VR_PE_EXTRAS
        self.injections_parameters = ['mass_1', 'mass_2', 'luminosity_distance']
            
    def update(self,**kwargs):
        '''
        This method updates the population models encoded in the wrapper. 
        
        Parameters
        ----------
        kwargs: flags
            The kwargs passed should be the population parameters given in self.population_parameters
        '''
        self.cw.update(**{key: kwargs[key] for key in self.cw.population_parameters})
        self.mw.update(**{key: kwargs[key] for key in self.mw.population_parameters})
        self.rw.update(**{key: kwargs[key] for key in self.rw.population_parameters})
                    
        if not self.scale_free:
            self.R0 = kwargs['R0']

    def _log_prob_EM(self,xp,wrapper,ms1,ms2,chi_1,cos_theta_jn,z,pe):
        '''
        Log of the EM probability of a wrapper of this module. For *_VR wrappers the output
        of self.strategy is used; scalar wrappers (also via NonVRPdetWrapper) are used for any strategy.
        '''
        if getattr(wrapper, 'is_vr_wrapper', False):
            result = wrapper(mass_1_source=ms1, mass_2_source=ms2, chi_1=chi_1,
                             cos_theta_jn=cos_theta_jn, redshift=z,
                             **{key: pe[key] for key in VR_PE_EXTRAS})
            if not isinstance(result, tuple):
                raise TypeError("A *_VR wrapper must return (prob_det_1ep, prob_det_2ep), "
                                f"got {type(result).__name__}.")
            prob = xp.asarray(result[STRATEGIES[self.strategy]], dtype=float)
        else:
            prob = xp.asarray(wrapper(mass_1_source=ms1, mass_2_source=ms2, chi_1=chi_1,
                                      cos_theta_jn=cos_theta_jn, redshift=z), dtype=float)
        return xp.log(xp.clip(prob, _PROB_FLOOR, None))
        
    def log_rate_PE_dark(self,prior,**kwargs):
        '''
        This method calculates the weights (CBC merger rate per year at detector) for the posterior samples.
        The EM factor is given by pdet_EM, which the likelihood sets to the pmiss wrapper for dark sirens.
        
        Parameters
        ----------
        prior: array
            Prior written in terms of the variables identified by self.event_parameters
        kwargs: flags
            The kwargs are identified by self.event_parameters. Note that if the prior is scale-free, the overall normalization will not be included.
        '''
        xp = get_module_array(prior)
        
        ms1, ms2, z = detector2source(kwargs['mass_1'],kwargs['mass_2'],kwargs['luminosity_distance'],self.cw.cosmology) 
        log_dVc_dz=xp.log(self.cw.cosmology.dVc_by_dzdOmega_at_z(z)*4*xp.pi)

        # Sum over posterior samples in Eq. 1.1 on the icarogw2.0 document
        log_weights=self.mw.log_pdf(ms1,ms2)+self.rw.rate.log_evaluate(z)+log_dVc_dz \
        -xp.log(prior)-xp.log(detector2source_jacobian(z,self.cw.cosmology))-xp.log1p(z)

        # Added EM modelling
        if self.pdet_EM is None:
            raise ValueError("pdet_EM is not set: it must be provided by the likelihood.")
        log_weights = log_weights + self._log_prob_EM(xp,self.pdet_EM,ms1,ms2,kwargs['chi_1'],kwargs['cos_theta_jn'],z,kwargs)
        
        if not self.scale_free:
            log_out = log_weights + xp.log(self.R0)
        else:
            log_out = log_weights
            
        return log_out

    def log_rate_PE_bright(self,prior,**kwargs):
        '''
        This method calculates the weights (CBC merger rate per year at detector) for the posterior samples.
        The redshift is the one of the EM counterpart (z_EM).
        NOTE: THE PROVIDED PEs must be matrices with N_ev X N_pos
        
        Parameters
        ----------
        prior: array
            Prior written in terms of the variables identified by self.event_parameters
        kwargs: flags
            The kwargs are identified by self.event_parameters. Note that if the prior is scale-free, the overall normalization will not be included.
        '''
        if self.pdet_EM is None:
            raise ValueError("pdet_EM is not set: it must be provided by the likelihood.")

        xp = get_module_array(prior)
        z = kwargs['z_EM']
        ms1, ms2 = kwargs['mass_1']/(1+z), kwargs['mass_2']/(1+z) # Source mass
    
        log_GW_dl_posterior = []
        fake_cosiota_matrix = []
        for i in range(kwargs['luminosity_distance'].shape[0]):
            # Restrict the integral for cosiota samples
            dlgw = self.cw.cosmology.z2dl(kwargs['z_EM'][i,:])

            idx_dlgw = np.where((kwargs['luminosity_distance'][i,:]>=dlgw.min()) & 
                                (kwargs['luminosity_distance'][i,:]<=dlgw.max()))[0]
            
            if idx_dlgw.shape[0]==0:
                log_GW_dl_posterior.append(-np.inf*xp.ones_like(kwargs['cos_theta_jn'][i,:]))
                # Saves the original PEs
                fake_cosiota_matrix.append(kwargs['cos_theta_jn'][i,:])
                continue

            # Resamples cosiota uniform in the GW likelihood volume
            fake_cosiota = np.random.uniform(kwargs['cos_theta_jn'][i,idx_dlgw].min(), kwargs['cos_theta_jn'][i,idx_dlgw].max(), 
                                             size=kwargs['cos_theta_jn'][i,:].shape[0])

            fake_cosiota_matrix.append(fake_cosiota)
            weig_ap =self.kde_dl_fits[i](xp.column_stack((dlgw,fake_cosiota)))

            log_GW_dl_posterior.append(weig_ap)

        # Matrix of distance likelihood evaulations for N_bright x N_PEs
        log_GW_dl_posterior = xp.vstack(log_GW_dl_posterior)
        fake_cosiota_matrix = xp.vstack(fake_cosiota_matrix)

        log_pdet = self._log_prob_EM(xp,self.pdet_EM,ms1,ms2,kwargs['chi_1'],fake_cosiota_matrix,z,kwargs)

        log_dVc_dz=xp.log(self.cw.cosmology.dVc_by_dzdOmega_at_z(z)*4*xp.pi)
        
        # Sum over posterior samples in Eq. 1.1 on the icarogw2.0 document. The 3*xp.log1p(z) includes jacobian from masses
        log_weights=(self.mw.log_pdf(ms1,ms2)+self.rw.rate.log_evaluate(z)+log_dVc_dz 
        -xp.log(prior)-3*xp.log1p(z)
        + log_pdet + log_GW_dl_posterior - 2*xp.log(self.cw.cosmology.z2dl(kwargs['z_EM']))) 
        # Added EM modelling, last term removes d2 prior on PEs

        if not self.scale_free:
            log_out = log_weights + xp.log(self.R0)
        else:
            log_out = log_weights
            
        return log_out

    def log_rate_injections(self,prior,**kwargs):
        '''
        This method calculates the weights (CBC merger rate per year at detector) for the injections.
        No EM selection is applied: injections are selected by the GW detectors only.
        
        Parameters
        ----------
        prior: array
            Prior written in terms of the variables identified by self.event_parameters
        kwargs: flags
            The kwargs are identified by self.event_parameters. Note that if the prior is scale-free, the overall normalization will not be included.
        '''
        xp = get_module_array(prior)
        
        ms1, ms2, z = detector2source(kwargs['mass_1'],kwargs['mass_2'],kwargs['luminosity_distance'],self.cw.cosmology) 
        log_dVc_dz=xp.log(self.cw.cosmology.dVc_by_dzdOmega_at_z(z)*4*xp.pi)
        
        # Sum over posterior samples in Eq. 1.1 on the icarogw2.0 document
        log_weights=self.mw.log_pdf(ms1,ms2)+self.rw.rate.log_evaluate(z)+log_dVc_dz-xp.log(prior)-xp.log(detector2source_jacobian(z,self.cw.cosmology))-xp.log1p(z)
        
        if not self.scale_free:
            log_out = log_weights + xp.log(self.R0)
        else:
            log_out = log_weights
            
        return log_out