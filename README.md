# Reasoning Router

A logistic regression model to
classify `reasoning_needed` vs
`lookup_only` user queries
in Telcenter.

## Download pretrained

```sh
source .venv/bin/activate
uv run -m main download models PRETRAINED
```

## RPC Server

Currently the server only exposes
the Inference API.

```sh
source .venv/bin/activate
uv run -m main serve
```

Add `--port=XXXX` if you want it
to listen at a different port.

Test (for default port at localhost):

```sh
curl http://localhost:8237/v1/infer --http1.1 -X POST -H 'Content-Type: text/plain' -d 'Gói SD-70 có ưu đãi gì không'
```

which should output `lookup_only`. Or:

```sh
curl http://localhost:8237/v1/infer --http1.1 -X POST -H 'Content-Type: text/plain' -d 'Gói nào rẻ nhất vậy'
```

which should output `reasoning_needed`. Or:

```sh
curl -s --write-out "\n\n<<< HTTP Code: %{http_code} >>>\n" http://localhost:8237/v1/infer --http1.1 -X POST
```

which should output:

    No input text?

    <<< HTTP Code: 400 >>>

The protocol is, you expect to get 200 and response
body being either `lookup_only` or `reasoning_needed`; or some
other HTTP status code, in which case the response body
contains the error message.
