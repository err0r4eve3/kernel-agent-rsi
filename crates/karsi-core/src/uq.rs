//! Pure-Rust uncertainty quantification primitives for budgeted kernel search:
//! - `EliteArchiveContext`
//! - `ConformalRiskCalibrator` (Angelopoulos et al., ICLR 2024)
//! - `BettingEProcessMonitor` (Waudby-Smith & Ramdas, JRSSB 2024)
//! - `ShapeEarlyStopper` & `calibrate_shape_stopper`
//! - `ShapeRouter` & `fit_router`

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Complementary error function `erfc(x)` using Abramowitz & Stegun 7.1.26.
/// Max absolute error < 1.5e-7.
pub fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let a1 = 0.254_829_592;
    let a2 = -0.284_496_736;
    let a3 = 1.421_413_741;
    let a4 = -1.453_152_027;
    let a5 = 1.061_405_429;
    let poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
    poly * (-x * x).exp()
}

fn norm_sf(z: f64) -> f64 {
    0.5 * erfc(z / std::f64::consts::SQRT_2)
}

fn sample_stdev(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 2 {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / (n as f64);
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / ((n - 1) as f64);
    var.sqrt()
}

fn monotone_envelope(values: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(values.len());
    let mut running = 0.0_f64;
    for &v in values {
        if v > running {
            running = v;
        }
        out.push(running);
    }
    out
}

/// Deterministic xorshift64 PRNG for serializable threshold mixing.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Rng64 {
    state: u64,
}

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateStep {
    pub step: i64,
    pub code: String,
    pub code_hash: String,
    pub measured: bool,
    pub compile_ok: bool,
    pub correct: bool,
    pub speedup: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EliteArchiveContext {
    pub capacity: usize,
    pub baseline_speedup: f64,
    pub min_rel_gain: f64,
    elites: Vec<CandidateStep>,
}

impl EliteArchiveContext {
    pub fn new(capacity: usize, baseline_speedup: f64, min_rel_gain: f64) -> Result<Self, String> {
        if capacity < 1 {
            return Err("capacity must be >= 1".into());
        }
        if !baseline_speedup.is_finite() || baseline_speedup <= 0.0 {
            return Err("baseline_speedup must be finite and positive".into());
        }
        if !min_rel_gain.is_finite() || min_rel_gain < 0.0 {
            return Err("min_rel_gain must be finite and >= 0".into());
        }
        Ok(Self {
            capacity,
            baseline_speedup,
            min_rel_gain,
            elites: Vec::new(),
        })
    }

    pub fn would_admit(&self, compile_ok: bool, correct: bool, speedup: f64) -> bool {
        if !(compile_ok && correct) || !speedup.is_finite() {
            return false;
        }
        if speedup <= self.baseline_speedup * (1.0 + self.min_rel_gain) {
            return false;
        }
        if self.elites.len() >= self.capacity {
            if let Some(last) = self.elites.last() {
                if speedup <= last.speedup * (1.0 + self.min_rel_gain) {
                    return false;
                }
            }
        }
        true
    }

    pub fn observe(&mut self, record: CandidateStep) -> bool {
        if !record.measured || !self.would_admit(record.compile_ok, record.correct, record.speedup) {
            return false;
        }
        self.elites.push(record);
        self.elites.sort_by(|a, b| {
            b.speedup
                .total_cmp(&a.speedup)
                .then_with(|| a.step.cmp(&b.step))
        });
        if self.elites.len() > self.capacity {
            self.elites.truncate(self.capacity);
        }
        true
    }

    pub fn best_speedup(&self) -> f64 {
        self.elites
            .first()
            .map(|r| r.speedup)
            .unwrap_or(self.baseline_speedup)
    }

    pub fn elites(&self) -> &[CandidateStep] {
        &self.elites
    }

    pub fn render_prompt_context(&self) -> String {
        if self.elites.is_empty() {
            return format!(
                "Current baseline speedup: {:.4}x. Propose an improved kernel.",
                self.baseline_speedup
            );
        }
        let mut blocks = vec![format!(
            "Best measured speedup so far: {:.4}x.",
            self.best_speedup()
        )];
        for (i, rec) in self.elites.iter().enumerate() {
            blocks.push(format!(
                "[Elite #{} | speedup={:.4}x]\n{}",
                i + 1,
                rec.speedup,
                rec.code
            ));
        }
        blocks.join("\n\n")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationState {
    pub k: usize,
    pub mix_prob: f64,
    pub n_cal: usize,
    pub alpha: f64,
    pub min_samples: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConformalRiskCalibrator {
    pub n_grid: usize,
    pub alpha: f64,
    pub m0: usize,
    pub audit_prob: f64,
    pub use_mix: bool,
    sum_mono_losses: Vec<f64>,
    m: usize,
    k: usize,
    mix_prob: f64,
    rng: Rng64,
}

impl ConformalRiskCalibrator {
    pub fn new(
        n_grid: usize,
        alpha: f64,
        m0: usize,
        audit_prob: f64,
        use_mix: bool,
        seed: u64,
    ) -> Result<Self, String> {
        if n_grid < 1 {
            return Err("n_grid must be >= 1".into());
        }
        if !(alpha > 0.0 && alpha < 1.0) {
            return Err("alpha must be in (0, 1)".into());
        }
        if !(0.0..=1.0).contains(&audit_prob) {
            return Err("audit_prob must be in [0, 1]".into());
        }
        Ok(Self {
            n_grid,
            alpha,
            m0,
            audit_prob,
            use_mix,
            sum_mono_losses: vec![0.0; n_grid],
            m: 0,
            k: 0,
            mix_prob: 0.0,
            rng: Rng64::new(seed),
        })
    }

    pub fn min_samples_for_alpha(&self) -> usize {
        (1.0 / self.alpha).ceil() as usize - 1
    }

    pub fn should_measure_full(&mut self) -> bool {
        if self.m < self.m0 {
            return true;
        }
        self.rng.next_f64() < self.audit_prob
    }

    fn recompute(&mut self) {
        if self.m == 0 {
            self.k = 0;
            self.mix_prob = 0.0;
            return;
        }
        let denom = (self.m + 1) as f64;
        let valid: Vec<bool> = self
            .sum_mono_losses
            .iter()
            .map(|&s| ((s + 1.0) / denom) <= self.alpha)
            .collect();
        if !valid[0] {
            self.k = 0;
            self.mix_prob = 0.0;
            return;
        }
        let mut k = 0;
        for (idx, ok) in valid.iter().enumerate() {
            if !ok {
                break;
            }
            k = idx;
        }
        self.k = k;
        if self.use_mix && k + 1 < self.n_grid {
            let delta = self.sum_mono_losses[k + 1] - self.sum_mono_losses[k];
            if delta > 0.0 {
                let raw = (self.alpha * denom - 1.0 - self.sum_mono_losses[k]) / delta;
                self.mix_prob = raw.clamp(0.0, 1.0 - 1e-12);
            } else {
                self.mix_prob = 0.0;
            }
        } else {
            self.mix_prob = 0.0;
        }
    }

    pub fn update(&mut self, loss_vec: &[f64]) -> Result<CalibrationState, String> {
        if loss_vec.len() != self.n_grid {
            return Err(format!(
                "expected loss_vec length {}, got {}",
                self.n_grid,
                loss_vec.len()
            ));
        }
        let mut parsed = Vec::with_capacity(self.n_grid);
        for (idx, &raw) in loss_vec.iter().enumerate() {
            if !raw.is_finite() || raw < -1e-12 || raw > 1.0 + 1e-12 {
                return Err(format!("loss_vec[{idx}] must lie in [0, 1], got {raw}"));
            }
            parsed.push(raw.clamp(0.0, 1.0));
        }
        if parsed[0].abs() > 1e-12 {
            return Err(format!(
                "index 0 must be measure-all with zero loss, got {}",
                loss_vec[0]
            ));
        }
        let mono = monotone_envelope(&parsed);
        for (acc, v) in self.sum_mono_losses.iter_mut().zip(mono.iter()) {
            *acc += v;
        }
        self.m += 1;
        self.recompute();
        Ok(self.state())
    }

    pub fn state(&self) -> CalibrationState {
        CalibrationState {
            k: self.k,
            mix_prob: self.mix_prob,
            n_cal: self.m,
            alpha: self.alpha,
            min_samples: self.min_samples_for_alpha(),
        }
    }

    pub fn sample_threshold_index(&mut self) -> usize {
        if self.use_mix && self.mix_prob > 0.0 && self.k + 1 < self.n_grid {
            if self.rng.next_f64() < self.mix_prob {
                return self.k + 1;
            }
        }
        self.k
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitorState {
    pub n: usize,
    pub mean_loss: f64,
    pub e_alarm: f64,
    pub e_cert: f64,
    pub alarmed: bool,
    pub certified: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BettingEProcessMonitor {
    pub alpha: f64,
    pub delta: f64,
    pub prior_weight: f64,
    pub max_bet_alarm: f64,
    pub max_bet_cert: f64,
    log_thresh: f64,
    n: usize,
    sum: f64,
    log_e_alarm: f64,
    log_e_cert: f64,
    alarmed: bool,
    certified: bool,
}

impl BettingEProcessMonitor {
    pub fn new(
        alpha: f64,
        delta: f64,
        prior_weight: f64,
        max_bet_alarm: f64,
        max_bet_cert: f64,
    ) -> Result<Self, String> {
        if !(alpha > 0.0 && alpha < 1.0) {
            return Err("alpha must be in (0, 1)".into());
        }
        if !(delta > 0.0 && delta < 1.0) {
            return Err("delta must be in (0, 1)".into());
        }
        if !prior_weight.is_finite() || prior_weight <= 0.0 {
            return Err("prior_weight must be > 0".into());
        }
        if !(max_bet_alarm > 0.0 && max_bet_alarm < 1.0)
            || !(max_bet_cert > 0.0 && max_bet_cert < 1.0)
        {
            return Err("max_bet values must be in (0, 1)".into());
        }
        Ok(Self {
            alpha,
            delta,
            prior_weight,
            max_bet_alarm,
            max_bet_cert,
            log_thresh: (1.0 / delta).ln(),
            n: 0,
            sum: 0.0,
            log_e_alarm: 0.0,
            log_e_cert: 0.0,
            alarmed: false,
            certified: false,
        })
    }

    pub fn update(&mut self, loss: f64) -> Result<MonitorState, String> {
        if !loss.is_finite() || loss < -1e-12 || loss > 1.0 + 1e-12 {
            return Err(format!("loss must lie in [0, 1], got {loss}"));
        }
        let x = loss.clamp(0.0, 1.0);
        let a = self.alpha;
        let mu_hat = (self.sum + self.prior_weight * a) / (self.n as f64 + self.prior_weight);
        let denom = (a * (1.0 - a)).max(1e-12);
        let nu = ((mu_hat - a) / denom).clamp(0.0, self.max_bet_alarm / a);
        let gam = ((a - mu_hat) / denom).clamp(0.0, self.max_bet_cert / (1.0 - a));

        self.log_e_alarm += (1.0 + nu * (x - a)).max(1e-15).ln();
        self.log_e_cert += (1.0 + gam * (a - x)).max(1e-15).ln();

        if self.log_e_alarm >= self.log_thresh {
            self.alarmed = true;
        }
        if self.log_e_cert >= self.log_thresh {
            self.certified = true;
        }
        self.n += 1;
        self.sum += x;
        Ok(self.state())
    }

    pub fn state(&self) -> MonitorState {
        MonitorState {
            n: self.n,
            mean_loss: if self.n > 0 {
                self.sum / (self.n as f64)
            } else {
                0.0
            },
            e_alarm: self.log_e_alarm.min(700.0).exp(),
            e_cert: self.log_e_cert.min(700.0).exp(),
            alarmed: self.alarmed,
            certified: self.certified,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShapeEarlyStopper {
    pub lambda: Option<f64>,
    pub k_min: usize,
    pub delta: f64,
    pub rule: String,
    pub sd_floor: f64,
    pub prior_sd: f64,
    pub incumbent_mean: Option<f64>,
    diffs: Vec<f64>,
    own: Vec<f64>,
}

impl ShapeEarlyStopper {
    pub fn new(
        lambda: Option<f64>,
        k_min: usize,
        delta: f64,
        rule: &str,
        sd_floor: f64,
        prior_sd: f64,
        incumbent_mean: Option<f64>,
    ) -> Result<Self, String> {
        if rule != "t" && rule != "bayes" {
            return Err(format!("unsupported rule: {rule} (expected 't' or 'bayes')"));
        }
        if k_min < 2 {
            return Err("k_min must be >= 2".into());
        }
        if sd_floor <= 0.0 || prior_sd <= 0.0 {
            return Err("sd_floor and prior_sd must be > 0".into());
        }
        Ok(Self {
            lambda,
            k_min,
            delta,
            rule: rule.into(),
            sd_floor,
            prior_sd,
            incumbent_mean,
            diffs: Vec::new(),
            own: Vec::new(),
        })
    }

    pub fn update(&mut self, log_sp_candidate: Option<f64>, log_sp_incumbent: Option<f64>) -> bool {
        let Some(cand) = log_sp_candidate else {
            return false;
        };
        self.own.push(cand);
        let Some(inc) = log_sp_incumbent else {
            return false;
        };
        self.diffs.push(cand - inc);
        let mut stop = self.rule_says_stop();
        if stop {
            if let Some(inc_mean) = self.incumbent_mean {
                let own_mean = self.own.iter().sum::<f64>() / (self.own.len() as f64);
                stop = inc_mean > own_mean;
            }
        }
        stop
    }

    fn rule_says_stop(&self) -> bool {
        let Some(lam) = self.lambda else {
            return false;
        };
        let k = self.diffs.len();
        if k < self.k_min {
            return false;
        }
        let mean_d = self.diffs.iter().sum::<f64>() / (k as f64);
        if !mean_d.is_finite() {
            return false;
        }
        let sd = sample_stdev(&self.diffs);
        let eff_sd = self.sd_floor.max(sd);
        if self.rule == "t" {
            if !lam.is_finite() {
                return false;
            }
            return (mean_d + lam * eff_sd / (k as f64).sqrt()) < -self.delta;
        }
        let prec = (1.0 / (self.prior_sd * self.prior_sd)) + ((k as f64) / (eff_sd * eff_sd));
        let post_mean = ((k as f64) * mean_d / (eff_sd * eff_sd)) / prec;
        let post_sd = (1.0 / prec).sqrt();
        let p_gt = norm_sf((-self.delta - post_mean) / post_sd);
        p_gt < lam
    }
}

pub fn calibrate_shape_stopper(
    lambdas: &[f64],
    loss_matrix: &[Vec<f64>],
    alpha: f64,
    bound: f64,
) -> Result<Option<f64>, String> {
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err("alpha must be in (0, 1)".into());
    }
    if bound <= 0.0 || lambdas.is_empty() || loss_matrix.is_empty() {
        return Err("invalid calibration inputs".into());
    }
    let mut order: Vec<usize> = (0..lambdas.len()).collect();
    order.sort_by(|&a, &b| lambdas[a].total_cmp(&lambdas[b]));
    let sorted_lams: Vec<f64> = order.iter().map(|&i| lambdas[i]).collect();

    let mut envelopes = Vec::with_capacity(loss_matrix.len());
    for (r, row) in loss_matrix.iter().enumerate() {
        if row.len() != lambdas.len() {
            return Err(format!("row {r} length mismatch"));
        }
        let reordered: Vec<f64> = order.iter().map(|&i| row[i]).collect();
        for &v in &reordered {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!("loss entries must lie in [0, 1], got {v}"));
            }
        }
        envelopes.push(monotone_envelope(&reordered));
    }

    let n_def = envelopes.len() as f64;
    let mut best = None;
    for (j, &lam) in sorted_lams.iter().enumerate() {
        let mean_loss = envelopes.iter().map(|e| e[j]).sum::<f64>() / n_def;
        if ((n_def * mean_loss) + bound) / (n_def + 1.0) > alpha {
            break;
        }
        best = Some(lam);
    }
    Ok(best)
}

fn transform_point(row: &[f64]) -> Result<Vec<f64>, String> {
    if row.is_empty() || row.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err("expected nonempty finite nonnegative features".into());
    }
    Ok(row.iter().map(|v| v.ln_1p()).collect())
}

fn euclid(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

fn idw_blend(point: &[f64], sites: &[Vec<f64>], scores: &[Vec<f64>]) -> Vec<f64> {
    let distances: Vec<f64> = sites.iter().map(|s| euclid(point, s)).collect();
    if let Some(pos) = distances.iter().position(|&d| d == 0.0) {
        return scores[pos].clone();
    }
    let scale = distances.iter().copied().fold(f64::INFINITY, f64::min);
    let weights: Vec<f64> = distances.iter().map(|&d| (scale / d).powi(2)).collect();
    let total: f64 = weights.iter().sum();
    let dims = scores[0].len();
    (0..dims)
        .map(|c| {
            weights
                .iter()
                .zip(scores.iter())
                .map(|(&w, s)| w * s[c])
                .sum::<f64>()
                / total
        })
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShapeRouter {
    pub sites: Vec<Vec<f64>>,
    pub winners: Vec<usize>,
    pub probes: Vec<[usize; 2]>,
    pub fallback: usize,
    pub bounds: Vec<[f64; 2]>,
    pub scores: Vec<Vec<f64>>,
}

impl ShapeRouter {
    pub fn select(&self, features: &[f64], extrapolate: bool) -> Result<usize, String> {
        let point = transform_point(features)?;
        if self.sites.is_empty() {
            return Err("router has no sites".into());
        }
        if point.len() != self.bounds.len() {
            return Err("feature dimension mismatch".into());
        }
        if !extrapolate
            && point
                .iter()
                .zip(self.bounds.iter())
                .any(|(&v, &[lo, hi])| v < lo || v > hi)
        {
            return Ok(self.fallback);
        }
        if !self.scores.is_empty() {
            if self.scores.len() != self.sites.len()
                || self.scores[0].is_empty()
                || self.scores.iter().any(|r| r.len() != self.scores[0].len())
            {
                return Err("router scores shape mismatch".into());
            }
            let blended = idw_blend(&point, &self.sites, &self.scores);
            let best = blended
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(self.fallback);
            return Ok(best);
        }
        let nearest = self
            .sites
            .iter()
            .enumerate()
            .min_by(|a, b| euclid(&point, a.1).total_cmp(&euclid(&point, b.1)))
            .map(|(i, _)| i)
            .unwrap_or(0);
        if nearest >= self.winners.len() {
            return Err("router winners length mismatch".into());
        }
        Ok(self.winners[nearest])
    }
}

pub fn fit_router<F>(
    features: &[Vec<f64>],
    candidates: usize,
    mut measure: F,
    budget: usize,
    fallback: usize,
    strategy: &str,
) -> Result<ShapeRouter, String>
where
    F: FnMut(usize, usize) -> f64,
{
    if !matches!(strategy, "interpolate" | "pair" | "full" | "project" | "midpoint") {
        return Err(format!("unknown strategy: {strategy}"));
    }
    if candidates == 0 || fallback >= candidates || budget < candidates {
        return Err("need valid fallback and budget >= candidates".into());
    }
    let full_rows = strategy == "full";
    let midpoint = strategy == "midpoint";
    let projected = matches!(strategy, "project" | "midpoint");

    let x: Vec<Vec<f64>> = features
        .iter()
        .map(|r| transform_point(r))
        .collect::<Result<_, _>>()?;
    if x.is_empty() {
        return Err("features must be nonempty".into());
    }
    let dim = x[0].len();
    if x.iter().any(|p| p.len() != dim) {
        return Err("feature rows must have equal dimension".into());
    }
    let bounds: Vec<[f64; 2]> = (0..dim)
        .map(|d| {
            let lo = x.iter().map(|p| p[d]).fold(f64::INFINITY, f64::min);
            let hi = x.iter().map(|p| p[d]).fold(f64::NEG_INFINITY, f64::max);
            [lo, hi]
        })
        .collect();

    let mut rows: BTreeMap<usize, BTreeMap<usize, f64>> = BTreeMap::new();
    let mut win: BTreeMap<usize, usize> = BTreeMap::new();
    let mut insert_order: Vec<usize> = Vec::new();
    let mut trace: Vec<[usize; 2]> = Vec::new();
    let mut pending: Vec<usize> = (0..x.len()).collect();

    let mut probe = |i: usize, arms: &[usize], rows: &mut BTreeMap<usize, BTreeMap<usize, f64>>, win: &mut BTreeMap<usize, usize>, insert_order: &mut Vec<usize>, trace: &mut Vec<[usize; 2]>, pending: &mut Vec<usize>| -> Result<(), String> {
        let mut costs = BTreeMap::new();
        for &a in arms {
            let t = measure(i, a);
            if !t.is_finite() || t <= 0.0 {
                return Err(format!("invalid measured latency: {t}"));
            }
            costs.insert(a, t.ln());
            trace.push([i, a]);
        }
        let best_arm = *costs
            .iter()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        rows.insert(i, costs);
        win.insert(i, best_arm);
        insert_order.push(i);
        pending.retain(|&p| p != i);
        Ok(())
    };

    let all_arms: Vec<usize> = (0..candidates).collect();
    let first = *pending
        .iter()
        .min_by(|&&a, &&b| {
            x[a].iter()
                .sum::<f64>()
                .total_cmp(&x[b].iter().sum::<f64>())
        })
        .unwrap();
    probe(first, &all_arms, &mut rows, &mut win, &mut insert_order, &mut trace, &mut pending)?;

    let anchors_limit = if strategy == "interpolate" {
        budget / candidates
    } else {
        3
    };
    while !pending.is_empty() && rows.len() < anchors_limit && trace.len() + candidates <= budget {
        let next = *pending
            .iter()
            .max_by(|&&a, &&b| {
                let da = rows.keys().map(|&j| euclid(&x[a], &x[j])).fold(f64::INFINITY, f64::min);
                let db = rows.keys().map(|&j| euclid(&x[b], &x[j])).fold(f64::INFINITY, f64::min);
                da.total_cmp(&db)
            })
            .unwrap();
        probe(next, &all_arms, &mut rows, &mut win, &mut insert_order, &mut trace, &mut pending)?;
    }

    if strategy == "interpolate" {
        let sites: Vec<Vec<f64>> = insert_order.iter().map(|&i| x[i].clone()).collect();
        let winners: Vec<usize> = insert_order.iter().map(|&i| win[&i]).collect();
        let scores: Vec<Vec<f64>> = insert_order
            .iter()
            .map(|&i| (0..candidates).map(|a| rows[&i][&a]).collect())
            .collect();
        return Ok(ShapeRouter {
            sites,
            winners,
            probes: trace,
            fallback,
            bounds,
            scores,
        });
    }

    while !pending.is_empty() && budget - trace.len() >= if full_rows { candidates } else { 2 } {
        let unique_wins: std::collections::BTreeSet<usize> = win.values().copied().collect();
        if projected && unique_wins.len() == 1 {
            if budget - trace.len() < candidates {
                break;
            }
            let next = *pending
                .iter()
                .max_by(|&&a, &&b| {
                    let da = rows.keys().map(|&j| euclid(&x[a], &x[j])).fold(f64::INFINITY, f64::min);
                    let db = rows.keys().map(|&j| euclid(&x[b], &x[j])).fold(f64::INFINITY, f64::min);
                    da.total_cmp(&db)
                })
                .unwrap();
            probe(next, &all_arms, &mut rows, &mut win, &mut insert_order, &mut trace, &mut pending)?;
            continue;
        }
        let mut cells: BTreeMap<usize, Vec<usize>> = rows.keys().map(|&j| (j, Vec::new())).collect();
        for &i in &pending {
            let nearest = *rows
                .keys()
                .min_by(|&&a, &&b| euclid(&x[i], &x[a]).total_cmp(&euclid(&x[i], &x[b])))
                .unwrap();
            cells.get_mut(&nearest).unwrap().push(i);
        }
        let mut best: Option<(f64, usize, usize, usize)> = None;
        for (&j, cell) in &cells {
            let a = win[&j];
            for &k in rows.keys() {
                let b = win[&k];
                if a == b || !rows[&j].contains_key(&b) || !rows[&k].contains_key(&a) {
                    continue;
                }
                let left = rows[&j][&b] - rows[&j][&a];
                let right = rows[&k][&a] - rows[&k][&b];
                if left + right == 0.0 {
                    continue;
                }
                for &i in cell {
                    let u = euclid(&x[i], &x[j]);
                    let v = euclid(&x[i], &x[k]);
                    let frac = u / (u + v);
                    let weight = 1.0 - (frac - left / (left + right)).abs();
                    let score = if midpoint {
                        frac
                    } else {
                        (cell.len() as f64) * right * weight * frac
                    };
                    if best.map(|(s, _, _, _)| score > s).unwrap_or(true) {
                        best = Some((score, i, a, b));
                    }
                }
            }
        }
        let Some((score, i, a, b)) = best else {
            break;
        };
        if score <= 0.0 {
            break;
        }
        let pair_arms = [a, b];
        let arms: &[usize] = if full_rows { &all_arms } else { &pair_arms };
        probe(i, arms, &mut rows, &mut win, &mut insert_order, &mut trace, &mut pending)?;
    }

    let sites: Vec<Vec<f64>> = insert_order.iter().map(|&i| x[i].clone()).collect();
    if !projected {
        let winners: Vec<usize> = insert_order.iter().map(|&i| win[&i]).collect();
        return Ok(ShapeRouter {
            sites,
            winners,
            probes: trace,
            fallback,
            bounds,
            scores: Vec::new(),
        });
    }

    let full_ids: Vec<usize> = insert_order
        .iter()
        .copied()
        .filter(|i| rows[i].len() == candidates)
        .collect();
    let anchors: Vec<Vec<f64>> = full_ids.iter().map(|&i| x[i].clone()).collect();
    let centered = |costs: &BTreeMap<usize, f64>| -> Vec<f64> {
        let mean = costs.values().sum::<f64>() / (costs.len() as f64);
        (0..candidates).map(|a| costs[&a] - mean).collect()
    };
    let dense: Vec<Vec<f64>> = full_ids.iter().map(|&i| centered(&rows[&i])).collect();

    let mut proj_scores = Vec::with_capacity(insert_order.len());
    for &i in &insert_order {
        let costs = &rows[&i];
        if costs.len() == candidates {
            proj_scores.push(centered(costs));
        } else {
            let mut z = idw_blend(&x[i], &anchors, &dense);
            let pair: Vec<usize> = costs.keys().copied().collect();
            let (a, b) = (pair[0], pair[1]);
            let delta = ((costs[&a] - costs[&b]) - (z[a] - z[b])) / 2.0;
            z[a] += delta;
            z[b] -= delta;
            proj_scores.push(z);
        }
    }
    let winners: Vec<usize> = proj_scores
        .iter()
        .map(|s| {
            s.iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx)
                .unwrap()
        })
        .collect();
    Ok(ShapeRouter {
        sites,
        winners,
        probes: trace,
        fallback,
        bounds,
        scores: proj_scores,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crc_cold_start_floor() {
        let mut cal = ConformalRiskCalibrator::new(4, 0.10, 0, 0.0, false, 42).unwrap();
        assert_eq!(cal.min_samples_for_alpha(), 9);
        for _ in 0..8 {
            let st = cal.update(&[0.0, 0.0, 0.0, 0.0]).unwrap();
            assert_eq!(st.k, 0);
        }
        let st9 = cal.update(&[0.0, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(st9.k, 3);
    }

    #[test]
    fn test_eprocess_alarm_and_cert() {
        let mut alarm = BettingEProcessMonitor::new(0.10, 0.05, 1.0, 0.5, 0.8).unwrap();
        for _ in 0..40 {
            alarm.update(0.6).unwrap();
        }
        assert!(alarm.state().alarmed);

        let mut cert = BettingEProcessMonitor::new(0.30, 0.05, 1.0, 0.5, 0.8).unwrap();
        for _ in 0..40 {
            cert.update(0.02).unwrap();
        }
        assert!(cert.state().certified);
    }

    #[test]
    fn test_shape_early_stopper_and_veto() {
        let mut t_stop = ShapeEarlyStopper::new(Some(0.5), 3, 0.05, "t", 0.10, 0.30, None).unwrap();
        assert!(!t_stop.update(Some(0.0), Some(0.5)));
        assert!(!t_stop.update(Some(0.0), Some(0.5)));
        assert!(t_stop.update(Some(0.0), Some(0.5)));

        let mut veto = ShapeEarlyStopper::new(Some(0.5), 3, 0.05, "bayes", 0.10, 0.30, Some(0.1)).unwrap();
        assert!(!veto.update(Some(0.4), Some(0.9)));
        assert!(!veto.update(Some(0.4), Some(0.9)));
        assert!(!veto.update(Some(0.4), Some(0.9)));

        let mut no_veto = ShapeEarlyStopper::new(Some(0.5), 3, 0.05, "bayes", 0.10, 0.30, None).unwrap();
        assert!(!no_veto.update(Some(0.4), Some(0.9)));
        assert!(!no_veto.update(Some(0.4), Some(0.9)));
        assert!(no_veto.update(Some(0.4), Some(0.9)));
    }

    #[test]
    fn test_calibrate_shape_stopper() {
        let lams = vec![1.0, 2.0, 3.0];
        let mat: Vec<Vec<f64>> = (0..20).map(|_| vec![0.0, 0.0, 0.5]).collect();
        let picked = calibrate_shape_stopper(&lams, &mat, 0.10, 1.0).unwrap();
        assert_eq!(picked, Some(2.0));
    }

    #[test]
    fn test_elite_archive_feedback_isolation() {
        let mut arc = EliteArchiveContext::new(2, 1.0, 0.05).unwrap();
        assert!(!arc.observe(CandidateStep {
            step: 1,
            code: "BAD_PRUNED".into(),
            code_hash: "h1".into(),
            measured: false,
            compile_ok: true,
            correct: true,
            speedup: 2.0,
        }));
        assert!(arc.observe(CandidateStep {
            step: 2,
            code: "GOOD_ELITE".into(),
            code_hash: "h2".into(),
            measured: true,
            compile_ok: true,
            correct: true,
            speedup: 1.25,
        }));
        let ctx = arc.render_prompt_context();
        assert!(ctx.contains("GOOD_ELITE"));
        assert!(!ctx.contains("BAD_PRUNED"));
    }

    #[test]
    fn test_fit_router_all_strategies() {
        let feats: Vec<Vec<f64>> = vec![
            vec![16.0, 128.0],
            vec![32.0, 256.0],
            vec![64.0, 512.0],
            vec![128.0, 1024.0],
            vec![256.0, 2048.0],
        ];
        for strat in ["interpolate", "pair", "full", "project", "midpoint"] {
            let router = fit_router(
                &feats,
                2,
                |i, a| if a == 0 { 10.0 + (i as f64) * 5.0 } else { 25.0 - (i as f64) * 4.0 },
                8,
                0,
                strat,
            )
            .unwrap();
            assert_eq!(router.select(&[16.0, 128.0], false).unwrap(), 0);
            assert_eq!(router.select(&[256.0, 2048.0], false).unwrap(), 1);
            // Outside bounding box returns fallback
            assert_eq!(router.select(&[1024.0, 8192.0], false).unwrap(), 0);
        }
    }

    #[test]
    fn test_round2_t_stopper_ucb_does_not_stop_noisy_faster_candidate() {
        // Control mean=1.0, candidate varies wildly (mean=0.90, net faster by -0.10, sd ~0.35).
        // With UCB sign `mean_d + lam * sd / sqrt(k)`, the upper confidence bound stays well above -delta
        // so the noisy candidate MUST NOT be early-stopped.
        let mut stopper = ShapeEarlyStopper::new(Some(1.0), 3, 0.05, "t", 0.10, 0.30, None).unwrap();
        assert!(!stopper.update(Some(1.0), Some(0.5)));
        assert!(!stopper.update(Some(1.0), Some(1.3)));
        assert!(!stopper.update(Some(1.0), Some(0.9)));
    }
}
