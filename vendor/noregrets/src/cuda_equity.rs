use rs_poker::core::{cuda::CudaRanker, Card};
use std::sync::{mpsc, OnceLock};
use std::thread::{self, JoinHandle};

const CAPACITY: usize = 8192;
const MAX_JOBS: usize = 32;

struct Job {
    hands: Vec<[Card; 7]>,
    reply: mpsc::SyncSender<Result<u64, String>>,
}

/// One CUDA context and reusable buffers per training run.
pub(crate) struct CudaEquity {
    jobs: Option<mpsc::Sender<Job>>,
    worker: Option<JoinHandle<()>>,
    error: OnceLock<String>,
}

impl CudaEquity {
    pub(crate) const MAX_ROLLOUTS: u32 = CAPACITY as u32 / 2;

    pub(crate) fn new() -> Result<Self, String> {
        let (jobs, pending) = mpsc::channel::<Job>();
        let (ready, status) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("noregrets-cuda".into())
            .spawn(move || {
                let mut ranker = match CudaRanker::new(CAPACITY as u32) {
                    Ok(ranker) => ranker,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                if ready.send(Ok(())).is_ok() {
                    serve(&pending, &mut ranker);
                }
            })
            .map_err(|error| format!("cannot start CUDA equity worker: {error}"))?;
        let instance = Self {
            jobs: Some(jobs),
            worker: Some(worker),
            error: OnceLock::new(),
        };
        status
            .recv()
            .map_err(|_| "CUDA equity worker stopped during startup".to_owned())??;
        Ok(instance)
    }

    pub(crate) fn points(&self, hands: Vec<[Card; 7]>) -> Result<u64, String> {
        if let Some(error) = self.error.get() {
            return Err(error.clone());
        }
        let (reply, result) = mpsc::sync_channel(1);
        let submit = || {
            self.jobs
                .as_ref()
                .ok_or("CUDA equity worker stopped")?
                .send(Job { hands, reply })
                .map_err(|_| "CUDA equity worker stopped".to_owned())?;
            result
                .recv()
                .map_err(|_| "CUDA equity worker stopped before returning a result".to_owned())?
        };
        let result = submit();
        if let Err(error) = &result {
            let _ = self.error.set(error.clone());
        }
        result
    }

    pub(crate) fn error(&self) -> Option<&str> {
        self.error.get().map(String::as_str)
    }
}

impl Drop for CudaEquity {
    fn drop(&mut self) {
        drop(self.jobs.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn serve(pending: &mpsc::Receiver<Job>, ranker: &mut CudaRanker) {
    let mut next = None;
    let mut batch = Vec::with_capacity(CAPACITY);
    let mut replies = Vec::with_capacity(MAX_JOBS);
    let mut ranks = Vec::with_capacity(CAPACITY);

    while let Some(first) = next.take().or_else(|| pending.recv().ok()) {
        batch.clear();
        replies.clear();
        let mut job = first;
        loop {
            batch.extend_from_slice(&job.hands);
            replies.push((batch.len(), job.reply));
            if replies.len() == MAX_JOBS {
                break;
            }
            let Ok(candidate) = pending.try_recv() else {
                break;
            };
            if batch.len() + candidate.hands.len() > CAPACITY {
                next = Some(candidate);
                break;
            }
            job = candidate;
        }
        let result = ranker.rank(&batch, &mut ranks);
        let mut start = 0;
        for (end, reply) in replies.drain(..) {
            let points = match &result {
                Ok(()) => Ok(ranks[start..end]
                    .chunks_exact(2)
                    .map(|pair| u64::from(pair[0] >= pair[1]) + u64::from(pair[0] > pair[1]))
                    .sum()),
                Err(error) => Err(error.clone()),
            };
            let _ = reply.send(points);
            start = end;
        }
        if result.is_err() {
            return;
        }
    }
}
