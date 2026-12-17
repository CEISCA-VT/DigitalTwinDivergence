import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
import torch

from DigitalTwin.analysis import euroc_data as data
from DigitalTwin.analysis import euroc_evaluate as evaluation
from DigitalTwin.analysis import euroc_frontend as frontend
from DigitalTwin.analysis import euroc_train as training
from DigitalTwin.analysis import deterministic_delivery_replay as legacy
from scripts.fetch_euroc import StoredMember


class EuRoCTests(unittest.TestCase):
    def test_all_outer_flights_excluded_from_training_validation(self):
        self.assertEqual(len(training.tasks()), 18)
        for flight in data.FLIGHTS:
            roles = training.split(flight)
            self.assertEqual(len(roles["train"]), 4)
            self.assertEqual(len(roles["validation"]), 1)
            self.assertNotIn(flight, roles["train"]+roles["validation"])
            self.assertFalse(set(roles["train"]) & set(roles["validation"]))
            self.assertEqual(set(roles["train"]+roles["validation"]+[flight]), set(data.FLIGHTS))

    def test_machine_hall_rejected(self):
        with self.assertRaises(ValueError):
            training.split("MH_01_easy")
        with self.assertRaises(ValueError):
            data.audit_flight(Path("absent"), "MH_01_easy")

    def test_body_reference_extrinsic_direction(self):
        T_RS = np.eye(4)
        T_RS[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        T_RS[:3, 3] = [2, 3, 1]
        T_BS = np.eye(4)
        T_BS[:3, 3] = [1, 0, 0]
        T_RB = T_RS @ np.linalg.inv(T_BS)
        np.testing.assert_allclose(T_RB[:3, 3], [2,2,1], atol=1e-12)
        np.testing.assert_allclose(T_RB @ T_BS, T_RS)

    def test_gap_and_out_of_support_reference_are_not_interpolated(self):
        stamps = np.array([0, 10, 100, 110], np.int64)*1_000_000
        poses = np.repeat(np.eye(4)[None],4,axis=0)
        poses[:,0,3] = stamps/1e9
        out, valid = data.interpolate_reference(stamps, poses, np.array([True,False,True]),
            np.array([-1,5,50,105,111],np.int64)*1_000_000)
        self.assertEqual(valid.tolist(), [False,True,False,True,False])
        self.assertTrue(np.isnan(out[~valid]).all())

    def test_aligned_reference_checks_full_provider_state_and_gaps(self):
        with tempfile.TemporaryDirectory() as directory:
            mav = Path(directory)
            folder = mav / "state_groundtruth_estimate0"
            folder.mkdir()
            stamps = np.array([0, 5, 10, 60], np.int64) * 1_000_000
            states = np.column_stack((stamps, np.zeros((4, 3)),
                np.tile([1., 0., 0., 0.], (4, 1)), np.zeros((4, 9))))
            pd.DataFrame(states).to_csv(folder / "data.csv", index=False)
            t, poses, valid = data.aligned_reference(mav)
            np.testing.assert_array_equal(t, stamps)
            self.assertEqual(valid.tolist(), [True, True, False])
            np.testing.assert_allclose(poses[:, :3, 3], 0)
            pd.DataFrame(states[:, :8]).to_csv(folder / "data.csv", index=False)
            with self.assertRaisesRegex(ValueError, "16 provider state fields"):
                data.aligned_reference(mav)

    def test_source_grid_keeps_missing_stereo_tick(self):
        right = 1_000_000_000 + np.arange(8, dtype=np.int64)*50_000_000
        left = np.delete(right, 4)
        stamps, paired = frontend.source_times(left, right, right[0], right[-1])
        np.testing.assert_array_equal(stamps, right[::2])
        self.assertEqual(paired.tolist(), [True, True, False, True])

    def test_reference_review_uses_relative_motion_not_world_gauge(self):
        stamps = np.arange(3000,dtype=np.int64)*10_000_000
        poses = np.repeat(np.eye(4)[None],len(stamps),axis=0)
        poses[:,0,3] = stamps/1e10
        poses[:,:3,:3] = Rotation.from_euler("z",(stamps/1e10)[:,None]).as_matrix()
        world_change = np.eye(4)
        world_change[:3,:3] = Rotation.from_euler("xyz",[.2,.1,-.3]).as_matrix()
        world_change[:3,3] = [3,2,1]
        processed = world_change @ poses
        with tempfile.TemporaryDirectory() as directory:
            mav = Path(directory)
            (mav/"state_groundtruth_estimate0").mkdir()
            def write_reference():
                xyzw = Rotation.from_matrix(processed[:,:3,:3]).as_quat()
                frame = pd.DataFrame(np.column_stack((processed[:,:3,3],xyzw[:,[3,0,1,2]],
                    np.zeros((len(stamps), 9)))))
                frame.insert(0,"timestamp",stamps)
                frame.to_csv(mav/"state_groundtruth_estimate0/data.csv",index=False)
            write_reference()
            result = data.processed_reference_diagnostic(mav,stamps,poses,np.ones(len(stamps)-1,bool))
            self.assertFalse(result["requires_review"])
            self.assertLess(result["p95_rotation_difference_deg"],1e-8)
            processed[:,:3,:3] = processed[:,:3,:3] @ Rotation.from_euler("x",(stamps/1e9*.15)[:,None]).as_matrix()
            write_reference()
            result = data.processed_reference_diagnostic(mav,stamps,poses,np.ones(len(stamps)-1,bool))
            self.assertTrue(result["requires_review"])

    def test_gyro_has_no_future_sample_access(self):
        stamps = np.arange(6,dtype=np.int64)*5_000_000
        samples = np.zeros((6,6))
        samples[:,2] = 1
        first = frontend.imu_interval(stamps,samples,0,10_000_000,np.eye(3))
        samples[3:] = 1e5
        second = frontend.imu_interval(stamps,samples,0,10_000_000,np.eye(3))
        np.testing.assert_allclose(first[0],second[0])
        np.testing.assert_allclose(first[1],second[1])
        np.testing.assert_allclose(Rotation.from_matrix(first[1]).as_rotvec(), [0,0,.01], atol=1e-12)

    def test_gru_and_windows_ignore_future_features(self):
        torch.manual_seed(1)
        features = np.random.default_rng(42).normal(size=(20,15))
        changed = features.copy()
        changed[11:] += 1e4
        model = training.CorrectionGRU(15, 8, 1).eval()
        with torch.no_grad():
            model.head.weight.fill_(.1)
            first = model(torch.from_numpy(training.windows(features,5)))
            second = model(torch.from_numpy(training.windows(changed,5)))
        torch.testing.assert_close(first[:11],second[:11])

    def test_serial_availability_keeps_timestamps_and_accumulates_backlog(self):
        t = np.array([0,100_000_000,200_000_000],np.int64)
        config = dict(capture_allowance_ms=25, minimum_frontend_compute_ms=100)
        ready = training.availability(t, [.15,.15,.15], [.001,.001,.001], config)
        np.testing.assert_array_equal(ready, [176_000_000,326_000_000,476_000_000])
        self.assertTrue((ready > t).all())

    def test_receiver_matches_existing_sampled_hold_evaluator(self):
        t = np.arange(0,5,.1)
        stamps = np.rint(t*1e9).astype(np.int64)
        for rate, delay in ((10,0),(5,50),(2,200)):
            indices, valid, age = evaluation.receiver_indices(stamps,stamps,stamps,rate,delay)
            delivered, _ = legacy.sampled_delivery(t, dict(rate_hz=rate,delay_ms=delay,jitter_sd_ms=0,loss_probability=0),42)
            np.testing.assert_array_equal(valid,delivered>=0)
            np.testing.assert_array_equal(indices[valid],delivered[valid])
            np.testing.assert_allclose(age[valid],t[valid]-t[delivered[valid]],atol=1e-12)

    def test_late_packet_does_not_replace_newer_source(self):
        t = np.array([0,100,200],np.int64)*1_000_000
        ready = np.array([50,350,250],np.int64)*1_000_000
        index, valid, _ = evaluation.receiver_indices(t,ready,np.array([250,350],np.int64)*1_000_000,10,0)
        self.assertEqual(index.tolist(),[2,2])
        self.assertTrue(valid.all())

    def test_rollout_respects_body_frame_and_no_correction_identity(self):
        initial = np.eye(4)
        initial[:3,:3] = Rotation.from_euler("z",90,degrees=True).as_matrix()
        delta = np.repeat(np.eye(4)[None],3,axis=0)
        delta[1:,0,3] = 1
        result = training.rollout(delta,np.zeros((3,6)),np.ones(6),initial,np.array([0,1,1]))
        np.testing.assert_allclose(result[-1,:3,3],[0,2,0],atol=1e-12)

    def test_complete_evaluator_refuses_partial_bank(self):
        with tempfile.TemporaryDirectory() as directory:
            data.save_json(Path(directory)/"full_audit.json",dict(schema="euroc_bank_v1",complete=False,verified_tasks=1,expected_tasks=18))
            with self.assertRaisesRegex(ValueError,"complete audited"):
                evaluation.validate_bank(Path(directory),Path(directory))

    def test_smoke_preparation_cannot_be_used_for_training(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)/data.FLIGHTS[0]
            data.save_json(folder/"preparation.json",dict(schema="euroc_prepared_v1",complete=False,flight=data.FLIGHTS[0]))
            with self.assertRaisesRegex(ValueError,"Complete, audited"):
                training.validate_prepared(Path(directory),data.FLIGHTS[0])

    def test_preserves_nonmonotone_qualification_pattern(self):
        self.assertEqual(evaluation.ledger_category("qualified","unqualified"),"degraded_only_qualification")
        self.assertEqual(evaluation.ledger_category("unobservable","qualified"),"unobservable_comparison")

    def test_failure_bursts_do_not_bridge_missing_evidence(self):
        q = np.arange(5,dtype=np.int64)*100_000_000
        metrics = evaluation.episodes(q,np.array([1,1,0,1,1],bool),np.zeros(5,bool),500_000_000)
        self.assertEqual(metrics["failure_episodes"],2)
        self.assertAlmostEqual(metrics["max_failure_episode_s"],.2)

    def test_three_dimensional_contract_detects_vertical_and_roll_errors(self):
        stamps = np.arange(101,dtype=np.int64)*100_000_000
        reference = np.repeat(np.eye(4)[None],len(stamps),axis=0)
        estimated = reference.copy()
        estimated[:,2,3] = .3
        estimated[:,:3,:3] = Rotation.from_euler("x",7,degrees=True).as_matrix()
        source = dict(timestamp_ns=stamps,availability_ns=stamps,pose=estimated,sensor_valid=np.ones(len(stamps),bool))
        ref = dict(timestamp_ns=stamps,pose=reference,valid_intervals=np.ones(len(stamps)-1,bool))
        service = dict(horizon_s=0,position_m=.2,rotation_deg=5,max_age_s=.2)
        config = dict(scoring_warmup_s=1,observable_requirement=.95,joint_requirement=.95,maximum_failure_duration_s=.5)
        result = evaluation.service_metrics(source,ref,stamps,service,dict(rate_hz=10,delay_ms=0),"hold",0,config)
        self.assertEqual(result["aggregate_outcome"],"unqualified")
        self.assertAlmostEqual(result["mean_position_error_m"],.3)
        self.assertAlmostEqual(result["mean_rotation_error_deg"],7.)

    def test_planar_contract_metrics_match_existing_full_replay(self):
        t = np.arange(0,45,.1)
        stamps = np.rint(t*1e9).astype(np.int64)
        x,y,heading = .2*t+.005*t*t, .3*np.sin(t/4), .01*t
        poses = np.repeat(np.eye(4)[None],len(t),axis=0)
        poses[:,:3,:3] = Rotation.from_euler("z",heading[:,None]).as_matrix()
        poses[:,0,3],poses[:,1,3] = x,y
        source = dict(timestamp_ns=stamps,availability_ns=stamps,pose=poses,sensor_valid=np.ones(len(t),bool))
        ref = dict(timestamp_ns=stamps,pose=poses,valid_intervals=np.ones(len(t)-1,bool))
        legacy_data = dict(time_s=t,gt_east_m=x,gt_north_m=y,gt_heading_rad=heading,
            estimate_east_m=x,estimate_north_m=y,estimate_heading_rad=heading)
        config = dict(scoring_warmup_s=legacy.base.PREFIX_S,observable_requirement=.95,joint_requirement=.8,maximum_failure_duration_s=.5)
        for horizon in (0,1,5):
            for rate,delay in ((10,0),(5,50),(2,200)):
                condition = dict(rate_hz=rate,delay_ms=delay,jitter_sd_ms=0,loss_probability=0)
                delivered,_ = legacy.sampled_delivery(t,condition,42)
                old = legacy.evaluate_indices(legacy_data,dict(horizon_s=horizon,family="global" if horizon==0 else "local",
                    pos_tol_m=.2,heading_tol_deg=5,aoi_limit_s=.61),delivered)
                new = evaluation.service_metrics(source,ref,stamps,dict(horizon_s=horizon,position_m=.2,rotation_deg=5,max_age_s=.61),
                    condition,"hold",0,config)
                self.assertEqual(old["observable_samples"],new["observable_samples"])
                for key in ("physical_satisfaction","freshness_satisfaction","joint_satisfaction"):
                    self.assertAlmostEqual(old[key],new[key],places=10)

    def test_predictive_receiver_uses_only_arrived_source_poses(self):
        stamps = np.arange(20,dtype=np.int64)*100_000_000
        poses = np.repeat(np.eye(4)[None],20,axis=0)
        poses[:,0,3] = stamps/1e9
        ready = stamps+100_000_000
        q = np.array([450_000_000],np.int64)
        args = (stamps,ready,poses,np.ones(20,bool),q,dict(rate_hz=10,delay_ms=0),"constant_velocity")
        first = evaluation.held_pose(*args)
        poses[4:,0,3] = 1e6
        second = evaluation.held_pose(*args)
        np.testing.assert_allclose(first[0],second[0])
        self.assertAlmostEqual(first[0][0,0,3],.45)
        self.assertAlmostEqual(first[2][0],.15)

    def test_task_audit_replays_increments_even_if_tampered_hashes_are_updated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = training.tasks()[0]
            prepared = root/"prepared"
            flight_path = prepared/task["test"]
            flight_path.mkdir(parents=True)
            t = np.arange(100,dtype=np.int64)*100_000_000
            delta = np.repeat(np.eye(4)[None],100,axis=0)
            features = np.zeros((100,15))
            features[1:,0] = .1
            valid = np.ones(100,bool)
            np.savez(flight_path/"sensor_features.npz",timestamp_ns=t,delta=delta,features=features,
                     sensor_valid=valid,frontend_elapsed_s=np.full(100,.05))
            data.save_json(flight_path/"initial_pose.json",dict(pose=np.eye(4).tolist()))
            config = dict(capture_allowance_ms=25,minimum_frontend_compute_ms=100,
                          training=dict(translation_correction_mps=1.,rotation_correction_radps=.5))
            signature = dict(config=config)
            folder = root/task["task_id"]
            folder.mkdir()
            inference = np.full(100,.001)
            ready = training.availability(t,np.full(100,.05),inference,config)
            pose = np.repeat(np.eye(4)[None],100,axis=0)
            def write_manifest():
                np.savez(folder/"trajectory.npz",timestamp_ns=t,availability_ns=ready,pose=pose,
                    baseline_pose=np.repeat(np.eye(4)[None],100,axis=0),sensor_valid=valid,
                    correction=np.zeros((100,6)),inference_elapsed_s=inference)
                roles = training.split(task["test"])
                data.save_json(folder/"manifest.json",dict(status="complete",signature=signature,task=task,split=roles,
                    normalization_flights=roles["train"],checkpoint_selection_flights=roles["validation"],
                    artifacts={"trajectory.npz":data.digest(folder/"trajectory.npz")}))
            write_manifest()
            self.assertTrue(training.audit_task(folder,task,signature,prepared)["independent_replay"])
            pose[-1,0,3] = 3
            write_manifest()
            with self.assertRaisesRegex(ValueError,"Independent increment replay"):
                training.audit_task(folder,task,signature,prepared)

    def test_nested_zip_reads_only_stored_member(self):
        inner = io.BytesIO()
        with zipfile.ZipFile(inner,"w") as z:
            z.writestr("mav0/sensor.yaml","example")
        outer = io.BytesIO()
        with zipfile.ZipFile(outer,"w",compression=zipfile.ZIP_STORED) as z:
            z.writestr("flight.zip",inner.getvalue())
        outer.seek(0)
        with zipfile.ZipFile(outer) as z:
            nested = StoredMember(outer,z.getinfo("flight.zip"))
            with zipfile.ZipFile(nested) as zi:
                self.assertEqual(zi.read("mav0/sensor.yaml"),b"example")


if __name__ == "__main__":
    unittest.main()
