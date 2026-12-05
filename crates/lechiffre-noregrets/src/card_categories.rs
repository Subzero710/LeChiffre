use crate::training::abstraction_config;
use noregrets::abstraction::{AbsConfig, Centroids, QUANTILES};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, io::Write, path::Path};

const FORMAT: &str = "lechiffre-equity-quantiles-v1";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CategoryInfo {
    pub format: String,
    pub samples_per_street: usize,
    pub seed: u64,
    pub sha256: String,
}

#[derive(Serialize, Deserialize)]
pub struct CardCategories {
    format: String,
    samples_per_street: usize,
    seed: u64,
    pub config: AbsConfig,
    pub centroids: Centroids,
}

pub(crate) fn validate_centroids(cfg: &AbsConfig, centroids: &Centroids) -> Result<(), String> {
    if cfg.postflop_buckets == 0
        || cfg.dist_runouts == 0
        || cfg.runout_rollouts == 0
        || [&centroids.flop, &centroids.turn].iter().any(|street| {
            street.len() != usize::from(cfg.postflop_buckets)
                || street.iter().any(|c| {
                    c.len() != QUANTILES
                        || c.iter().any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
                        || c.windows(2).any(|p| p[0] > p[1])
                })
        })
    {
        return Err("invalid equity-quantile card categories".into());
    }
    Ok(())
}

pub fn load(path: &Path) -> Result<(CardCategories, CategoryInfo), String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let categories: CardCategories = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if categories.format != FORMAT
        || categories.samples_per_street < usize::from(categories.config.postflop_buckets)
        || serde_json::to_value(&categories.config).map_err(|e| e.to_string())?
            != serde_json::to_value(abstraction_config()).map_err(|e| e.to_string())?
    {
        return Err("incompatible learned card categories".into());
    }
    validate_centroids(&categories.config, &categories.centroids)?;
    let info = CategoryInfo {
        format: categories.format.clone(),
        samples_per_street: categories.samples_per_street,
        seed: categories.seed,
        sha256: format!("{:x}", Sha256::digest(&bytes)),
    };
    Ok((categories, info))
}

pub fn learn(out: &Path, samples: usize, seed: u64, threads: usize) -> Result<(), String> {
    let config = abstraction_config();
    if threads == 0 || samples < usize::from(config.postflop_buckets) {
        return Err("positive threads and at least 12 samples per street required".into());
    }
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    // Reserve the destination before starting the expensive computation.
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out)
        .map_err(|e| format!("{}: {e}; use a new category file", out.display()))?;
    eprintln!(
        "Apprentissage des categories : {samples} situations par tour, 12 categories flop/turn."
    );
    let result = (|| {
        let centroids = pool.install(|| Centroids::train(&config, samples, seed));
        validate_centroids(&config, &centroids)?;
        let categories = CardCategories {
            format: FORMAT.into(),
            samples_per_street: samples,
            seed,
            config,
            centroids,
        };
        file.write_all(&serde_json::to_vec_pretty(&categories).map_err(|e| e.to_string())?)
            .and_then(|_| file.sync_all())
            .map_err(|e| e.to_string())
    })();
    drop(file);
    if result.is_err() {
        let _ = fs::remove_file(out);
    }
    result
}
