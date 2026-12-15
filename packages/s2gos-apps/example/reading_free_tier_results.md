# Reading standard-tier results without credentials

The standard-tier service (`observation-simulation-demo`) returns its outputs as S3
references, for example:

```json
"dataset": {"href": "s3://s2gos-output/free_tier_v2/gobabeb/december/camera/aerial_camera.zarr", "x-cid": "s3ovh"}
```

The objects under `s3://s2gos-output/free_tier_v2/` are `public-read` on OVH Object
Storage, so anyone can read them without credentials. A client has to be told to read
them that way:

```python
so = {
    "anon": True,                                        # no credentials, unsigned requests
    "endpoint_url": "https://s3.de.io.cloud.ovh.net",    # OVH, not AWS
    "config_kwargs": {"s3": {"addressing_style": "virtual"}},
}

# Image (RGB camera runs only)
image = client.read_job_result(job_id, output_name="image", storage_options=so)

# Dataset
dataset = client.read_job_result(
    job_id,
    output_name="dataset",
    engine="zarr",
    zarr_format=2,
    consolidated=True,
    storage_options=so,
)
```

For Sentinel-2 MSI results, also pass a group, such as
`group="measurements/reflectance/r10m"` (or `r20m`, `r60m`). The product root holds
only groups, no variables.

## Why `zarr_format=2` and `consolidated=True`

**The stores are zarr v2 with consolidated metadata.** Each store has `.zmetadata`,
`.zgroup` and `.zattrs`, and no v3 `zarr.json`.

**Anonymous readers get `403`, not `404`, for keys that do not exist.** The objects are
public, but listing the bucket is not. Without list permission, S3 (and OVH) answers a
request for a missing key with `403 Forbidden`, so that it does not reveal whether the
key exists:

| Anonymous request                    | Response |
|--------------------------------------|----------|
| `aerial_camera.zarr/.zmetadata`      | 200      |
| `aerial_camera.zarr/zarr.json`       | 403      |
| `aerial_camera.zarr/does-not-exist`  | 403      |

**zarr 3 (zarr-python >= 3, as in recent Python 3.13 environments) probes the format by
default.** It first requests the v3 `zarr.json`, and falls back to v2 only if that key is
reported missing. Here the probe gets `403`, which zarr treats as an error rather than as
"missing". The read fails with:

```
JobResultReadError: Job result reader failure:
* XarrayDatasetReader: Forbidden
```

Passing `zarr_format=2` skips the probe. Passing `consolidated=True` makes zarr read
the whole store layout from `.zmetadata` in one request. Without it, zarr may look for
per-array metadata or other optional keys that do not exist, which also come back as
`403`. With both options, every key zarr requests exists and is public.

zarr 2 never asks for `zarr.json`, so with zarr 2 the read works without these options.
Passing them anyway is harmless.

Image reads are not affected: they fetch a single file that exists.

## Why `anon`, `endpoint_url` and `addressing_style`

- **`anon: True`:** without it, the client tries to sign requests and fails with
  `Unable to locate credentials` when no S3 keys are configured.
- **`endpoint_url`:** the bucket is on OVH (`s3.de.io.cloud.ovh.net`). Without it,
  boto3 sends the requests to AWS.
- **`addressing_style: virtual`:** OVH rejects unsigned path-style requests
  (`https://s3.de.io.cloud.ovh.net/s2gos-output/...`) with `400 InvalidRequest — Not S3
  request`. It accepts virtual-hosted requests
  (`https://s2gos-output.s3.de.io.cloud.ovh.net/...`).

## What would remove the need for these options

- **Allow anonymous `s3:ListBucket` on the `free_tier_v2/` prefix:** missing keys then
  return `404`, so the zarr 3 format probe falls back to v2 by itself. The catch: the
  list of files becomes public too, not only their contents.
- **Convert the stores to zarr v3:** `zarr.json` then exists and the probe succeeds.
- **Have the service return the reader options with each result:** the client then
  applies them, and users pass nothing.
