# Frozen development parity and extraction resource gate

The [data contract](configs/data_contract.json), [32-image sample](intake/parity_sample.json) and [manifest hashes](intake/manifest_lock.json) are fixed before inference. Require the independent amended-intake verification to pass. Use the exact released encoder and the previously pinned CPU adapter; no transform alternatives are tried.

Process the 32 images in their frozen manifest order, in batches of **10, 10, 10 and 2**, with one numerical thread, no workers, frozen evaluation mode and `torch.no_grad()`. This matches the author's batch-size ceiling. Preserve all per-image error records even if an early image fails. Compare float32 extracted and released vectors using float64 error arithmetic. Every image must satisfy relative L2 ≤1e-4 (denominator max(reference norm, 1e-12)) and max absolute coordinate difference ≤5e-4. No aggregate substitute, retries with changed settings or tolerance relaxation.

For each batch measure CPU from ZIP image reads through decoding, preprocessing, stacking, CPU forward inference and output copying. Divide by the **actual** batch size to obtain measured CPU per image. Include the first cold inference and the final short batch; exclude neither from the maximum. Weight loading, imports and reference-vector loading are charged as parity CPU even though they lie outside the batch-path interval. This is batched throughput accounting, not a claim that individual images have separately timed convolution work.

After the parity command finishes and its entire CPU charge is recorded, require:

`charged parity/extraction CPU + 1 second gate-bookkeeping allowance + 2 × max(batch CPU / actual batch size) × 5,500 ≤ 2,400`.

The one-second allowance conservatively covers gate bookkeeping; it does not raise the cap. Also retain the cumulative 28,800-second ceiling, 3,600-second analysis reserve and 2 GiB RSS limit. Full extraction is eligible only if every numerical check and the measured projection pass. Any material failure is recorded and stops the study before test extraction. Future test extraction must use the same batch size, CPU, decoding and transform with no labels read into its pipeline.
