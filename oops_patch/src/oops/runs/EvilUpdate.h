/*
 * (C) Copyright 2024 Meteorologisk Institutt.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#pragma once

#include <cmath>
#include <memory>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "eckit/config/Configuration.h"
#include "eckit/config/LocalConfiguration.h"
#include "eckit/mpi/Comm.h"

#include "oops/assimilation/ControlIncrement.h"
#include "oops/assimilation/ControlVariable.h"
#include "oops/assimilation/ControlVector.h"
#include "oops/assimilation/CostFunction.h"
#include "oops/assimilation/DualVector.h"
#include "oops/assimilation/HMatrix.h"
#include "oops/assimilation/HtMatrix.h"
#include "oops/assimilation/RinvMatrix.h"
#include "oops/assimilation/SpectralSqrtLMP.h"
#include "oops/assimilation/instantiateCostFactory.h"
#include "oops/assimilation/instantiateEvilMinFactory.h"
#include "oops/assimilation/instantiateSqrtLMPFactory.h"
#include "oops/base/Departures.h"
#include "oops/base/Ensemble.h"
#include "oops/base/Increment4D.h"
#include "oops/base/instantiateCovarFactory.h"
#include "oops/generic/instantiateObsErrorFactory.h"
#include "oops/generic/instantiateTlmFactory.h"
#include "oops/interface/Geometry.h"
#include "oops/interface/Increment.h"
#include "oops/interface/Model.h"
#include "oops/interface/Variables.h"
#include "oops/runs/Application.h"
#include "oops/util/ConfigFunctions.h"
#include "oops/util/DateTime.h"
#include "oops/util/ECUtilities.h"
#include "oops/util/Logger.h"
#include "oops/util/abor1_cpp.h"

namespace oops {

template <typename MODEL>
class EvilUpdate : public Application {
  using BMatrix_ = BMatrix<MODEL>;
  using CtrlInc_ = ControlIncrement<MODEL>;
  using CtrlVariable_ = ControlVariable<MODEL>;
  using CtrlVec_ = ControlVector<MODEL>;
  using Departures_ = Departures<MODEL>;
  using Dual_ = DualVector<MODEL>;
  using Ensemble_ = Ensemble<MODEL>;
  using Geometry_ = Geometry<MODEL>;
  using HMatrix_ = HMatrix<MODEL>;
  using HtMatrix_ = HtMatrix<MODEL>;
  using Increment_ = Increment<MODEL>;
  using Increment4D_ = Increment4D<MODEL>;
  using Model_ = Model<MODEL>;
  using RinvMatrix_ = RinvMatrix<MODEL>;
  using SqrtLMP_ = SpectralSqrtLMP<MODEL>;
  using State_ = State<MODEL>;
  using Variables_ = Variables<MODEL>;

 public:
  // -----------------------------------------------------------------------------
  EvilUpdate() {
    instantiateCostFactory<MODEL>();
    instantiateCovarFactory<MODEL>();
    instantiateEvilMinFactory<MODEL>();
    instantiateSqrtLMPFactory<MODEL>();
    instantiateObsErrorFactory<MODEL>();
    instantiateTlmFactory<MODEL>();
  }
  // -----------------------------------------------------------------------------
  virtual ~EvilUpdate() {}
  // -----------------------------------------------------------------------------
  /*
Implementation of EVIL algorithms to update ensemble members (similar function
to an EDA).

A minimization is performed in control (IncrCtlVec), primal (Increment) or dual
(Observations) space, using either the SQRTPLanczos, PLanczos or the RPLanczos
minimizer, respectively. Ritz pairs are computed as a by-product, each Ritz pair
containing:
- an eigenvalue \theta
- one or two eigenvectors:
  + z^c in control space,
  + (\bar{z}^p, \hat{z}^p) in primal space,
  + (\bar{z}^d, \hat{z}^d) in dual space

Without an additional inner-loop preconditioner, the eigenvectors are linked:
- In primal space: \hat{z}^p = B \bar{z}^p
- In dual space: \hat{z}^d = HBH^T \bar{z}^d
- Between control and primal spaces: \hat{z}^p = U z^c and z^c = U^T \bar{z}^p
- Between primal and dual spaces: \hat{z}^d = H \hat{z}^p and \hat{z}^p = BH^T
\bar{z}^d and \bar{z}^p = H^T \bar{z}^d

EVIL updates for 1 <= k <= N:
 - S-EVIL: x^a_k = x^b_k + \sum_{l=1}^{N_e} w^S_{kl} \hat{z}^p_l
 - D-EVIL: x^a_k = x^b_k + \sum_{l=1}^{N_e} w^D_{kl} \hat{z}^p_l
 - R-EVIL: x^a_k = x^r_k + \sum_{l=1}^{N_e} w^R_{kl} \hat{z}^p_l

where:
- N is the number of ensemble members (randomized or read)
- N_e is the number of pre-computed Ritz pairs
- x^r_k is a vector generated with the randomization of B
- The weights are given by:
  + S-EVIL: w^S_{kl} = 1/\theta_l (\hat{z}^d_l)^T R{-1} (y_k - Hx^b_k)
    where y_k = R^{1/2} \eta is a random observations perturbation
  + D-EVIL: w^D_{kl} = -(1 - 1/\sqrt{theta_l}) (\bar{z}^p_l)^T x^b_k
  + R-EVIL: w^S_{kl} = -(1 - 1/\sqrt{theta_l}) (\bar{z}^p_l)^T x^r_k

For explicit, non-direct R-EVIL in control space with an additional LMP P,
the saved pairs instead approximate K z_i = theta_i z_i, where
K = P^{-1/2} A P^{-1/2} and A is the Hessian in OOPS control coordinates
(including its JbMatrix block, not necessarily the identity for bias controls).
The model-space direction is then h_i = U P^{-1/2} z_i, not U z_i.
For a normalized white control draw xi_k, the update is
  x^a_k = U P^{-1/2} xi_k
          + sum_i (theta_i^{-1/2} - 1) (z_i^T xi_k) h_i.
Thus P^{-1/2} acts on both the baseline draw and the Ritz directions; the
projection weights use xi_k before applying P^{-1/2}. The unpreconditioned
relations above are recovered when P = I. Transposes use the full control
dot product, including state, model-auxiliary and observation-auxiliary parts.

Reference:
https://journals.ametsoc.org/view/journals/mwre/144/10/mwr-d-15-0252.1.xml
  */
  int execute(const eckit::Configuration &fullConfig) const {
    // Get EVIL parameters
    const eckit::LocalConfiguration evilConfig(fullConfig, "evil");

    // Setup EVIL filter
    const std::string filter = evilConfig.getString("filter");
    ASSERT(filter == "S" || filter == "D" || filter == "R");

    // Use direct formulation for "D" and "R" filters
    const bool directFormulation = evilConfig.getBool("direct formulation", false);

    // Setup EVIL space ("control, "primal" or "dual")
    const std::string solverSpace = evilConfig.getString("solver space");
    ASSERT(solverSpace == "control" || solverSpace == "primal" ||
           solverSpace == "dual");

    // Use explicit randomization
    const bool explicitRandomization = evilConfig.getBool("explicit randomization", false);
    const bool deterministicECV = evilConfig.getBool("deterministic ECV variance", false);
    if (deterministicECV && (filter != "R" || solverSpace != "control" ||
                            !explicitRandomization || directFormulation)) {
      ABORT("Deterministic ECV variance requires non-direct R-EVIL in control space");
    }

    // Setup resolution
    const eckit::LocalConfiguration resolConfig(fullConfig, "resolution");
    const Geometry_ resol(resolConfig);

    // Setup model
    const eckit::LocalConfiguration modelConfig(fullConfig, "model");
    const Model_ model(resol, modelConfig);

    // Setup variables
    const eckit::LocalConfiguration varConfig(fullConfig, "variables");
    const Variables_ vars(varConfig);
    std::vector<std::string> ecvVars;
    if (varConfig.has("variables_ecv")) {
      varConfig.get("variables_ecv", ecvVars);
    }
    // Save signed model-coordinate Ritz directions (log-space for flux ECVs),
    // before any ensemble weight or
    // variance calculation: h_i = U P^{-1/2} z_i in control-solver mode.
    const bool writeECVRitz = evilConfig.getBool("write ECV ritz vectors",
        evilConfig.has("variance diagnostics") ? false : !ecvVars.empty());
    if (writeECVRitz && ecvVars.empty()) {
      ABORT("EVIL ECV Ritz output requires variables.variables_ecv");
    }
    // An explicit policy suppresses diagnostics in production. Standalone
    // legacy configurations retain their old variance-block behaviour.
    const bool explicitDiagnostics = evilConfig.has("variance diagnostics");
    const std::string varianceDiagnostics = evilConfig.getString(
        "variance diagnostics", fullConfig.has("variance reduction") ? "all" : "none");
    const std::string diagnosticFields = evilConfig.getString("variance diagnostic fields", "full");
    if (varianceDiagnostics != "none" && varianceDiagnostics != "final" &&
        varianceDiagnostics != "all") ABORT("Invalid EVIL variance diagnostics policy");
    if (diagnosticFields != "ecv" && diagnosticFields != "full")
      ABORT("Invalid EVIL variance diagnostic fields");
    if (varianceDiagnostics != "none" && diagnosticFields == "ecv" && ecvVars.empty())
      ABORT("EVIL ECV variance diagnostics require variables.variables_ecv");
    const bool writeECVVariance = evilConfig.getBool("write ECV variance diagnostics",
                                                   !explicitDiagnostics);

    // Setup cost function
    const eckit::LocalConfiguration cfConf(fullConfig, "cost_function");
    std::unique_ptr<CostFunction<MODEL> > J(
        CostFactory<MODEL>::create(cfConf, resol, model));
    Log::trace() << "EvilUpdate: cost function has been set up" << std::endl;

    // Initialize first guess from background
    CtrlVariable_ xx(J->jb().getBackground());

    // Linearize cost function
    PostProcessor<State_> post;
    std::vector<eckit::LocalConfiguration> iterconfs;
    fullConfig.get("variational.iteration", iterconfs);
    if (iterconfs.empty()) ABORT("EVIL requires a linearization iteration");
    if (evilConfig.has("linearization first guess")) {
      xx.read(eckit::LocalConfiguration(evilConfig, "linearization first guess"));
      Log::info() << "EVIL: restored final minimization input first guess" << std::endl;
    } else if (evilConfig.getInt("linearization iteration", iterconfs[0].getInt("iteration", 0)) != 0) {
      ABORT("EVIL requires the final minimization input first guess for restarted outer loops");
    }
    J->linearize(xx, iterconfs[0], post);

    // Setup variance reduction
    eckit::LocalConfiguration outputConf;
    if (fullConfig.has("variance output")) {
      outputConf = eckit::LocalConfiguration(fullConfig, "variance output");
    } else if (fullConfig.has("variance reduction")) {
      outputConf = eckit::LocalConfiguration(fullConfig, "variance reduction");
    }
    eckit::LocalConfiguration varRedConfTemplate(outputConf);
    if (fullConfig.has("variance reduction"))
      varRedConfTemplate = eckit::LocalConfiguration(fullConfig, "variance reduction");
    if (varianceDiagnostics != "none" && !fullConfig.has("variance reduction"))
      ABORT("EVIL variance diagnostics require a variance reduction output template");
    auto writeSampleVariance = [&](const Ensemble_ &ensemble, const std::string &index) {
      Increment_ variance = ensemble.variance();
      eckit::LocalConfiguration conf(varRedConfTemplate);
      util::seekAndReplace(conf, "%iteration%", index);
      if (diagnosticFields == "ecv") conf.set("ecv_only", true);
      util::setMPI(conf, eckit::mpi::comm().size());
      variance.write(conf);
    };

    // Define linearizing state
    const State_ xb(xx.state()[0]);

    // Setup H matrix
    std::unique_ptr<HMatrix_> HMatrix;
    if (filter == "S" || solverSpace == "dual") {
      Log::info() << "Setup H matrix" << std::endl;
      HMatrix.reset(new HMatrix_(*J));
    }

    // Setup Ht matrix
    std::unique_ptr<HtMatrix_> HtMatrix;
    if (solverSpace == "dual") {
      Log::info() << "Setup Ht matrix" << std::endl;
      HtMatrix.reset(new HtMatrix_(*J));
    }

    // Setup R matrix
    std::unique_ptr<RinvMatrix_> RinvMatrix;
    if (filter == "S") {
      Log::info() << "Setup inverse R matrix" << std::endl;
      RinvMatrix.reset(new RinvMatrix_(*J));
    }

    // Setup B matrix
    std::unique_ptr<BMatrix_> BMatrix;
    if (filter == "R" || solverSpace == "control" || solverSpace == "dual") {
      Log::info() << "Setup B matrix" << std::endl;
      BMatrix.reset(new BMatrix_(*J));
    }

    // The SQRTPLanczosEVIL Ritz vectors diagonalize P^{-1/2} A P^{-1/2},
    // where A is the B-preconditioned Hessian and P is the inner-loop LMP.
    // Restore the *processed* LMP checkpoint from that minimization.  It is
    // already at the final resolution, orthogonalized and eigenvalue-capped;
    // running postprocess() a second time would change the operator.
    std::unique_ptr<SqrtLMP_> lmp;
    bool needModelAuxRitz = false;
    bool needObsAuxRitz = false;
    if (evilConfig.has("preconditioner")) {
      if (filter != "R" || solverSpace != "control" || !explicitRandomization) {
        ABORT("EVIL preconditioner requires R filter, control space and explicit randomization");
      }
      const eckit::LocalConfiguration lmpConf(evilConfig, "preconditioner");
      const eckit::LocalConfiguration lmpOptions(lmpConf, "configuration");
      const eckit::LocalConfiguration lmpRestart(lmpConf, "restart");
      const eckit::LocalConfiguration savedLmp(lmpRestart, "preconditioner");
      needModelAuxRitz = savedLmp.has("ctlvecModAux");
      needObsAuxRitz = savedLmp.has("ctlvecsObsAux");
      lmp = SqrtLMPFactory<MODEL>::create(lmpOptions, *J);
      lmp->restart(lmpRestart);
      Log::info() << "Restored the EVIL minimizer preconditioner" << std::endl;
    } else if (fullConfig.has("minimizer.preconditioner") &&
               filter == "R" && solverSpace == "control") {
      ABORT("EVIL needs the final minimizer preconditioner checkpoint");
    }

    // Read analysis if available
    std::unique_ptr<State_> xa;
    if (fullConfig.has("analysis")) {
      Log::info() << "Read analysis" << std::endl;
      eckit::LocalConfiguration anaConf(fullConfig, "analysis");
      xa.reset(new State_(resol, model, anaConf));
    }

    // Setup ensemble of backgrounds perturbations
    eckit::LocalConfiguration ensConfig(fullConfig, "ensemble of backgrounds");
    const int requestedMembers = ensConfig.getInt("members");
    if (requestedMembers < 2) ABORT("EVIL sampling requires at least two members");
    const size_t nens = static_cast<size_t>(requestedMembers);
    Log::info() << "EVIL ensemble size: " << nens
          << ", ECV field count: " << ecvVars.size() << std::endl;
    util::expandEnsembleTemplate(ensConfig, nens);
    Ensemble_ Xb(xb.validTime(), ensConfig);
    std::vector<CtrlVec_> dvVec;
    if (filter == "R") {
      // Randomize ensemble of backgrounds perturbations
      Log::info() << "Randomize ensemble of backgrounds perturbations" << std::endl;
      Xb.build(xb, resol);
      CtrlInc_ dx(J->jb());
      for (size_t ie = 0; ie < nens; ++ie) {
        if (explicitRandomization) {
          // Use explicit randomization + B square-root
          CtrlVec_ dv(J->jb());
          dv.zero();
          dv.state().random();
          BMatrix->multiplySqrt(dv, dx);
          Xb[ie] = dx.state()[dx.state().first()];
          if (solverSpace == "control") {
            dvVec.push_back(dv);
          }
        } else {
          // Use internal Jb randomization
          J->jb().randomize(dx);
          Xb[ie] = dx.state()[dx.state().first()];
        }
      }
      Xb.to_perturbations();
    } else {
      // Read ensemble of backgrounds perturbations
      Log::info() << "Read ensemble of backgrounds" << std::endl;
      Xb.linearize(xb, resol);
    }

    // Normalize control vector ensemble if needed
    if (dvVec.size() > 0) {
      CtrlVec_ dvMean(J->jb());
      const double rMean = 1.0/static_cast<double>(nens);
      dvMean.zero();
      for (size_t ie = 0; ie < nens; ++ie) {
        dvMean += dvVec[ie];
      }
      dvMean *= rMean;
      const double rPert = 1.0/std::sqrt(static_cast<double>(nens-1));
      for (size_t ie = 0; ie < nens; ++ie) {
        dvVec[ie] -= dvMean;
        dvVec[ie] *= rPert;
      }
    }

    // Preserve the background variance separately from Ritz-pair index 0.
    if (varianceDiagnostics != "none") writeSampleVariance(Xb, "background");

    // Convert ensemble of backgrounds perturbations from primal to dual space
    std::vector<Dual_> HXb;
    if (filter == "S" || solverSpace == "dual") {
      // Setup ControlIncrement and DualVector
      CtrlInc_ dx(J->jb());
      Dual_ dy;
      for (unsigned jj = 0; jj < J->nterms(); ++jj) {
        dy.append(J->jterm(jj).newDualVector());
      }

      for (size_t ie = 0; ie < nens; ++ie) {
        // Apply H matrix to Xb members
        dx.state()[dx.state().first()] = Xb[ie];
        HMatrix->multiply(dx, dy);
        HXb.push_back(dy);
      }
    }

    // Compute difference between observations and background perturbations
    std::vector<Dual_> ypertVec;
    if (filter == "S") {
      // Generate and store normalized observation perturbations
      for (size_t ie = 0; ie < nens; ++ie) {
        Dual_ ypert;
        for (unsigned jj = 0; jj < J->nterms(); ++jj) {
          if (J->jterm(jj).classname() == "Jo") {
            ypert.append(J->jterm(jj).randomizeCovar());
          } else {
            ypert.append(J->jterm(jj).newDualVector());
          }
        }
        ypertVec.push_back(ypert);
      }

      // Compute and subtract observation perturbations mean
      Dual_ ypertMean;
      for (unsigned jj = 0; jj < J->nterms(); ++jj) {
        ypertMean.append(J->jterm(jj).newDualVector());
      }
      ypertMean.zero();
      for (size_t ie = 0; ie < nens; ++ie) {
        ypertMean += ypertVec[ie];
      }
      ypertMean *= 1.0 / static_cast<double>(nens);
      for (size_t ie = 0; ie < nens; ++ie) {
        ypertVec[ie] -= ypertMean;
      }

      for (size_t ie = 0; ie < nens; ++ie) {
        // Normalize perturbations
        ypertVec[ie] *= 1.0/std::sqrt(static_cast<double>(nens-1));

        // Compute perturbations difference
        ypertVec[ie] -= HXb[ie];

        // Apply R inverse on difference
        RinvMatrix->multiply(ypertVec[ie], HXb[ie]);
      }
    }

    // Read eigenvalues
    Log::info() << "Read eigenvalues" << std::endl;
    std::vector<double> evals;
    size_t niterMax;
    const eckit::mpi::Comm &comm(eckit::mpi::comm());
    if (comm.rank() == 0) {
      std::string line;
      std::ifstream evalsFile(evilConfig.getString("eigenvalues").c_str());
      if (!evalsFile.is_open()) ABORT("Unable to open eigenvalues file");
      while (evalsFile.peek() != EOF) {
        std::getline(evalsFile, line);
        evals.push_back(std::stod(line));
      }
      evalsFile.close();
      niterMax = evals.size();
      comm.broadcast(niterMax, 0);
      comm.broadcast(evals, 0);
    } else {
      comm.broadcast(niterMax, 0);
      evals.resize(niterMax);
      comm.broadcast(evals, 0);
    }

    // Get number of Ritz pairs
    const size_t niter = evilConfig.getInt("number of ritz pairs", niterMax);
    Log::info() << "Number of Ritz pairs: " << niter << " (max. " << niterMax
                      << ")" << std::endl;
    ASSERT(niter <= niterMax);
    for (size_t ii = 0; ii < niter; ++ii) {
      if (!std::isfinite(evals[ii]) || evals[ii] <= 0.0)
        ABORT("EVIL requires finite, strictly positive Ritz eigenvalues");
    }

    eckit::LocalConfiguration ritzConfTemplate(evilConfig, "ritz vectors");
    if ((needModelAuxRitz && !ritzConfTemplate.has("ctlvecModAux")) ||
        (needObsAuxRitz && !ritzConfTemplate.has("ctlvecsObsAux"))) {
      ABORT("EVIL needs full control-space Ritz vectors for the minimizer preconditioner");
    }

    // The state marginal also receives white auxiliary-control noise through
    // P and the Ritz correction. Only the auxiliary span of these low-rank
    // operators can reach the state: sample that span in its own dot product.
    // This is exactly equivalent to full auxiliary white noise for state output,
    // without adding model-specific random APIs or sampling inactive controls.
    if (filter == "R" && solverSpace == "control" && explicitRandomization) {
      using AuxDirection = std::pair<ModelAuxCtlVec<MODEL>, ObsAuxCtlVecs<MODEL>>;
      std::vector<AuxDirection> auxiliaryBasis;
      auto addAuxiliaryDirection = [&](const CtrlVec_ &v) {
        AuxDirection a(v.modVar(), v.obsVar());
        auto norm2 = [&]() { return a.first.dot_product_with(a.first)
                                 + a.second.dot_product_with(a.second); };
        const double initialNorm2 = norm2();
        if (!std::isfinite(initialNorm2)) ABORT("Non-finite EVIL auxiliary direction");
        if (initialNorm2 <= 0.0) return;
        for (int pass = 0; pass < 2; ++pass) {
          for (const auto &q : auxiliaryBasis) {
            const double weight = a.first.dot_product_with(q.first)
                                + a.second.dot_product_with(q.second);
            a.first.axpy(-weight, q.first);
            a.second.axpy(-weight, q.second);
          }
        }
        const double length2 = norm2();
        if (!std::isfinite(length2)) ABORT("Non-finite EVIL auxiliary basis norm");
        if (length2 <= 1.0e-24 * initialNorm2) return;
        const double scale = 1.0/std::sqrt(length2);
        a.first *= scale;
        a.second *= scale;
        auxiliaryBasis.push_back(a);
      };
      if (lmp) for (const auto &v : lmp->vectors()) addAuxiliaryDirection(*v);
      CtrlVec_ v(J->jb());
      for (size_t ii = 0; ii < niter; ++ii) {
        eckit::LocalConfiguration c(ritzConfTemplate);
        util::seekAndReplace(c, "%iteration%", ii+1, 0);
        util::setMPI(c, comm.size());
        v.zero();
        v.read(c);
        addAuxiliaryDirection(v);
      }
      std::mt19937 generator(evilConfig.getInt("random seed", 1000));
      std::normal_distribution<double> normal(0.0, 1.0);
      for (const auto &q : auxiliaryBasis) {
        std::vector<double> draws(nens, 0.0);
        if (comm.rank() == 0) for (double &value : draws) value = normal(generator);
        comm.broadcast(draws, 0);
        double mean = 0.0;
        for (double value : draws) mean += value/static_cast<double>(nens);
        for (size_t ie = 0; ie < nens; ++ie) {
          const double weight = (draws[ie]-mean)/std::sqrt(static_cast<double>(nens-1));
          dvVec[ie].modVar().axpy(weight, q.first);
          dvVec[ie].obsVar().axpy(weight, q.second);
        }
      }
      Log::info() << "EVIL auxiliary sampling rank: " << auxiliaryBasis.size() << std::endl;
    }

    // diag(C) = diag(B) + sum_j (p_j^-1-1) (U u_j)^2
    //                      + sum_i (theta_i^-1-1) (U P^-1/2 z_i)^2.
    // No random estimate enters the cycled ECV diagonal. Atmospheric entries
    // of this workspace are not meaningful and are never published.
    std::unique_ptr<Increment_> ecvPosterior;
    auto addDiagonal = [&](double coefficient, const Increment_ &direction) {
      Increment_ square(direction);
      square.schur_product_with(direction);
      ecvPosterior->axpy(coefficient, square);
    };
    if (deterministicECV) {
      if (ecvVars.empty() || J->jb().jbState().nstates() != 1)
        ABORT("Deterministic ECV variance requires ECVs and a single background state");
      const auto &state = J->jb().getFirstGuessIncrement().state();
      ecvPosterior.reset(new Increment_(state[state.first()], false));
      J->jb().jbState().covar().ecvVariance(*ecvPosterior);
      eckit::LocalConfiguration priorConf;
      priorConf.set("filename", "EVIL_prior_variance.cv");
      priorConf.set("window_length", outputConf.getString("window_length"));
      priorConf.set("ecv_only", true);
      priorConf.set("poolIO", false);
      if (writeECVVariance) ecvPosterior->write(priorConf);
      if (lmp) {
        if (lmp->classname() != "RitzSqrtLMP" && lmp->classname() != "SpectralSqrtLMP")
          ABORT("Deterministic ECV variance requires an orthonormal spectral LMP");
        const auto &vectors = lmp->vectors();
        const auto &values = lmp->eigenvalues();
        ASSERT(vectors.size() == values.size());
        CtrlInc_ direction(J->jb());
        for (size_t ii = 0; ii < vectors.size(); ++ii) {
          if (!std::isfinite(values[ii]) || values[ii] <= 0.0)
            ABORT("Invalid eigenvalue in EVIL preconditioner");
          for (size_t jj = 0; jj <= ii; ++jj) {
            const double expected = ii == jj ? 1.0 : 0.0;
            const double gram = vectors[ii]->dot_product_with(*vectors[jj]);
            if (!std::isfinite(gram) || std::abs(gram-expected) > 1.0e-6)
              ABORT("EVIL preconditioner vectors are not orthonormal");
          }
          BMatrix->multiplySqrt(*vectors[ii], direction);
          addDiagonal(1.0/values[ii]-1.0, direction.state()[direction.state().first()]);
        }
      }
      priorConf.set("filename", "EVIL_preconditioned_variance.cv");
      if (writeECVVariance) ecvPosterior->write(priorConf);
    }

    // Copy ensemble of backgrounds to initialize ensemble of analyses
    Ensemble_ Xa(Xb);

    // In control space the posterior square root is P^{-1/2} K^{-1/2},
    // K = P^{-1/2} A P^{-1/2}.  Apply P^{-1/2} to every background draw,
    // including the components outside the retained Ritz subspace.
    if (lmp && !directFormulation) {
      CtrlVec_ preconditionedDv(J->jb());
      CtrlInc_ preconditionedDx(J->jb());
      for (size_t ie = 0; ie < nens; ++ie) {
        lmp->inverseMultiplySqrt(dvVec[ie], preconditionedDv);
        BMatrix->multiplySqrt(preconditionedDv, preconditionedDx);
        Xa[ie] = preconditionedDx.state()[preconditionedDx.state().first()];
      }
    }

    // Set ensemble to zero for the direct formulation
    if ((filter == "D" || filter == "R") && directFormulation) {
      for (size_t ie = 0; ie < nens; ++ie) {
        Xa[ie].zero();
      }
    }

    // Loop over Ritz pairs
    for (size_t iiter = 0; iiter < niter; ++iiter) {
      // Prepare Ritz vectors configurations
      eckit::LocalConfiguration ritzCtlConf(ritzConfTemplate);
      util::seekAndReplace(ritzCtlConf, "%iteration%", iiter+1, 0);
      eckit::LocalConfiguration ritzBarConf(ritzConfTemplate);
      util::seekAndReplace(ritzBarConf, "%pattern%", "bar");
      util::seekAndReplace(ritzBarConf, "%iteration%", iiter+1, 0);
      eckit::LocalConfiguration ritzHatConf(ritzConfTemplate);
      util::seekAndReplace(ritzHatConf, "%pattern%", "hat");
      util::seekAndReplace(ritzHatConf, "%iteration%", iiter+1, 0);

      // Initialize Ritz vectors
      std::unique_ptr<CtrlVec_> ritzCtl;
      std::unique_ptr<CtrlInc_> ritzHatPrimal;
      std::unique_ptr<CtrlInc_> ritzBarPrimal;
      std::unique_ptr<Dual_> ritzHatDual;
      std::unique_ptr<Dual_> ritzBarDual;

      if (solverSpace == "control") {
        // Read Ritz vector in control space
        ritzCtl.reset(new CtrlVec_(J->jb()));
        ritzCtl->zero();
        util::setMPI(ritzCtlConf, eckit::mpi::comm().size());
        ritzCtl->read(ritzCtlConf);
        const double ritzNorm2 = ritzCtl->dot_product_with(*ritzCtl);
        if (!std::isfinite(ritzNorm2) || std::abs(ritzNorm2-1.0) > 1.0e-6)
          ABORT("EVIL Ritz vector is not normalized in the full control metric");

        // Compute second Ritz vector in primal space
        ritzHatPrimal.reset(new CtrlInc_(J->jb()));
        if (lmp) {
          CtrlVec_ preconditionedRitz(J->jb());
          lmp->inverseMultiplySqrt(*ritzCtl, preconditionedRitz);
          BMatrix->multiplySqrt(preconditionedRitz, *ritzHatPrimal);
        } else {
          BMatrix->multiplySqrt(*ritzCtl, *ritzHatPrimal);
        }

        if (filter == "D" || (filter == "R" && dvVec.size() == 0)) {
          // Compute first Ritz vector in primal space (WARNING: requires B inverse)
          ritzBarPrimal.reset(new CtrlInc_(J->jb()));
          J->jb().multiplyBinv(*ritzHatPrimal, *ritzBarPrimal);
        }

        if (filter == "S") {
          // Compute second Ritz vector in dual space
          ritzHatDual.reset(new Dual_());
          for (unsigned jj = 0; jj < J->nterms(); ++jj) {
            ritzHatDual->append(J->jterm(jj).newDualVector());
          }
          HMatrix->multiply(*ritzHatPrimal, *ritzHatDual);
        }
      } else if (solverSpace == "primal") {
        // Read second Ritz vector in primal space
        ritzHatPrimal.reset(new CtrlInc_(J->jb()));
        Increment_ incr(resol, vars, xb.validTime());
        util::setMPI(ritzHatConf, eckit::mpi::comm().size());
        incr.read(ritzHatConf);
        ritzHatPrimal->state()[ritzHatPrimal->state().first()] = incr;

        if (filter == "D" || filter == "R") {
          // Read first Ritz vector in primal space
          ritzBarPrimal.reset(new CtrlInc_(J->jb()));
          util::setMPI(ritzBarConf, eckit::mpi::comm().size());
          incr.read(ritzBarConf);
          ritzBarPrimal->state()[ritzBarPrimal->state().first()] = incr;
        }

        if (filter == "S") {
          // Compute second Ritz vector in dual space
          ritzHatDual.reset(new Dual_());
          for (unsigned jj = 0; jj < J->nterms(); ++jj) {
            ritzHatDual->append(J->jterm(jj).newDualVector());
          }
          HMatrix->multiply(*ritzHatPrimal, *ritzHatDual);
        }
      } else if (solverSpace == "dual") {
        if (filter == "S") {
          // Read second Ritz vector in primal space
          ritzHatDual.reset(new Dual_());
          for (unsigned jj = 0; jj < J->nterms(); ++jj) {
            ritzHatDual->append(J->jterm(jj).newDualVector());
          }
          util::setMPI(ritzHatConf, eckit::mpi::comm().size());
          ritzHatDual->read(ritzHatConf);
        }

        // Read first Ritz vector in primal space
        ritzBarDual.reset(new Dual_());
        for (unsigned jj = 0; jj < J->nterms(); ++jj) {
          ritzBarDual->append(J->jterm(jj).newDualVector());
        }
        util::setMPI(ritzBarConf, eckit::mpi::comm().size());
        ritzBarDual->read(ritzBarConf);

        // Compute first Ritz vectors in primal space
        ritzBarPrimal.reset(new CtrlInc_(J->jb()));
        HtMatrix->multiply(*ritzBarDual, *ritzBarPrimal);

        // Compute second Ritz vectors in primal space
        ritzHatPrimal.reset(new CtrlInc_(J->jb()));
        BMatrix->multiply(*ritzBarPrimal, *ritzHatPrimal);
      }

      if (deterministicECV) {
        addDiagonal(1.0/evals[iiter]-1.0,
                    ritzHatPrimal->state()[ritzHatPrimal->state().first()]);
      }

      if (writeECVRitz) {
        // Use the IFS increment GRIB writer, restricted to its ECV container.
        // One-based numbering matches the saved control-space z_i files.
        // All temporal ECV slots in the first state are written, as for Xb/Xa.
        eckit::LocalConfiguration ecvRitzConf;
        const std::string filename = "EVIL_ritz_h_" + std::to_string(iiter + 1) + ".grib";
        ecvRitzConf.set("filename", filename);
        ecvRitzConf.set("window_length", outputConf.getString("window_length"));
        ecvRitzConf.set("ecv_only", true);
        ecvRitzConf.set("poolIO", false);
        Log::info() << "Write ECV Ritz direction " << iiter + 1
                    << " (eigenvalue " << evals[iiter] << "): ECV_"
                    << filename << std::endl;
        ritzHatPrimal->state()[ritzHatPrimal->state().first()].write(ecvRitzConf);
      }

      // Update analysis perturbations
      for (size_t ie = 0; ie < nens; ++ie) {
        // Compute weight
        double weight;
        if (filter == "S") {
          weight = (1.0/evals[iiter])*ritzHatDual->dot_product_with(HXb[ie]);
        } else if (filter == "D" || (filter == "R" && dvVec.size() == 0)) {
          if (directFormulation) {
            weight = 1.0/std::sqrt(evals[iiter])
              *ritzBarPrimal->state()[ritzBarPrimal->state().first()].dot_product_with(Xb[ie]);
          } else {
            weight = -(1.0-1.0/std::sqrt(evals[iiter]))
              *ritzBarPrimal->state()[ritzBarPrimal->state().first()].dot_product_with(Xb[ie]);
          }
        } else {
          ASSERT(dvVec.size() == nens);
          if (directFormulation) {
            weight = 1.0/std::sqrt(evals[iiter])*ritzCtl->dot_product_with(dvVec[ie]);
          } else {
            weight = -(1.0-1.0/std::sqrt(evals[iiter]))*ritzCtl->dot_product_with(dvVec[ie]);
          }
        }

        // Update analysis perturbation
        Xa[ie].axpy(weight, ritzHatPrimal->state()[ritzHatPrimal->state().first()]);
      }

      // Compute analysis variance
      if (varianceDiagnostics == "all") writeSampleVariance(Xa, std::to_string(iiter));
    }

    if (varianceDiagnostics == "final") writeSampleVariance(Xa, "final");
    if (deterministicECV && writeECVVariance && !fullConfig.has("posterior variance")) {
      eckit::LocalConfiguration conf(outputConf);
      conf.set("filename", "EVIL_posterior_variance.cv");
      conf.set("ecv_only", true);
      conf.set("poolIO", false);
      ecvPosterior->write(conf);
    }

    // Write posterior variance before rescaling perturbations for member output.
    if (fullConfig.has("posterior variance")) {
      eckit::LocalConfiguration posteriorVarianceConf(fullConfig,
                                                       "posterior variance");
      util::setMPI(posteriorVarianceConf, eckit::mpi::comm().size());
      Log::info() << "Write posterior variance: "
                  << posteriorVarianceConf.getString("filepath", ".") << "/"
                  << posteriorVarianceConf.getString("filename") << std::endl;
      if (!deterministicECV || !posteriorVarianceConf.getBool("ecv_only", false)) {
        Increment_ posteriorVariance = Xa.variance();
        posteriorVariance.write(posteriorVarianceConf);
      }
      if (deterministicECV) {
        // ECV-only production writes the deterministic diagonal directly.
        // Legacy full-field output still retains its sampled atmosphere.
        eckit::LocalConfiguration ecvConf(posteriorVarianceConf);
        ecvConf.set("ecv_only", true);
        ecvConf.set("poolIO", false);
        ecvPosterior->write(ecvConf);
        Log::info() << "EVIL: published deterministic ECV posterior variance" << std::endl;
      }
    }

    // Compute and write ensemble of analyses when requested.
    if (fullConfig.has("ensemble of analyses")) {
      Log::info() << "Compute and write ensemble of analyses" << std::endl;
      eckit::LocalConfiguration xaPertConfTemplate(fullConfig, "ensemble of analyses");
      util::expandEnsembleTemplate(xaPertConfTemplate, nens);
      std::vector<eckit::LocalConfiguration> xaPertConfs =
        xaPertConfTemplate.getSubConfigurations("state");
      for (size_t ie = 0; ie < nens; ++ie) {
        Xa[ie] *= std::sqrt(static_cast<double>(nens - 1));
        util::setMPI(xaPertConfs[ie], eckit::mpi::comm().size());
        if (fullConfig.has("analysis")) {
          // Add analysis perturbations to the analysis and write
          State_ xaPert(*xa);
          xaPert += Xa[ie];
          xaPert.write(xaPertConfs[ie]);
        } else {
          // Write analysis perturbations directly
          Xa[ie].write(xaPertConfs[ie]);
        }
      }
    }

    return 0;
  }
  // -----------------------------------------------------------------------------
 private:
  std::string appname() const {
    return "oops::EvilUpdate<" + MODEL::name() + ">";
  }
  // -----------------------------------------------------------------------------
};

}  // namespace oops
