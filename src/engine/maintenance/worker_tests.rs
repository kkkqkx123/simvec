    use super::scheduler::{checkpoint_queued, finish_job, try_begin_collection};
use super::*;

    #[test]
    fn job_queue_routing_matches_class() {
        assert!(MaintenanceJob::Checkpoint("c".to_string()).is_priority());
        assert!(MaintenanceJob::Drain("c".to_string()).is_priority());
        assert!(!MaintenanceJob::Build("c".to_string()).is_priority());
        assert!(!MaintenanceJob::Compact("c".to_string()).is_priority());
        assert_eq!(
            MaintenanceJob::Build("c".to_string()).inflight_key(),
            "c".to_string()
        );
        assert_eq!(
            MaintenanceJob::Compact("c".to_string()).inflight_key(),
            "compact:c".to_string()
        );
        assert_eq!(
            MaintenanceJob::Checkpoint("c".to_string()).collection(),
            "c"
        );
    }

    #[test]
    fn execution_guard_is_per_collection() {
        let executing = Mutex::new(HashSet::new());
        assert!(try_begin_collection(&executing, "a"));
        assert!(!try_begin_collection(&executing, "a"));
        assert!(try_begin_collection(&executing, "b"));
        let in_flight = Mutex::new(HashSet::from([
            "compact:a".to_string(),
            "checkpoint:a".to_string(),
        ]));
        assert!(checkpoint_queued(&in_flight, "a"));
        assert!(!checkpoint_queued(&in_flight, "b"));
        finish_job(
            &in_flight,
            &executing,
            &MaintenanceJob::Checkpoint("a".to_string()),
        );
        assert!(!checkpoint_queued(&in_flight, "a"));
        assert!(!executing.lock().contains("a"));
        assert!(executing.lock().contains("b"));
    }
