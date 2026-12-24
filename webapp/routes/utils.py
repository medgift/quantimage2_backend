import os
from functools import wraps

import requests
from flask import abort, g, jsonify, request
from jose import JWTError, ExpiredSignatureError
from jose.exceptions import JWTClaimsError
import numpy as np

from config import oidc_client

KEYCLOAK_RESOURCE_ACCESS = "resource_access"
KEYCLOAK_ROLES = "roles"

KEYCLOAK_REALM_PUBLIC_KEY = None


def role_required(role_name):
    def decorator(func):
        @wraps(func)
        def authorize(*args, **kwargs):
            token_decoded = decode_token(g.token)

            if (
                not os.environ["KEYCLOAK_QUANTIMAGE2_FRONTEND_CLIENT_ID"]
                in token_decoded[KEYCLOAK_RESOURCE_ACCESS]
            ) or (
                not role_name
                in token_decoded[KEYCLOAK_RESOURCE_ACCESS][
                    os.environ["KEYCLOAK_QUANTIMAGE2_FRONTEND_CLIENT_ID"]
                ][KEYCLOAK_ROLES]
            ):
                abort(401)  # not authorized

            return func(*args, **kwargs)

        return authorize

    return decorator


def decorate_if_possible(request):

    try:
        authorization = request.headers["Authorization"]

        if authorization.startswith("Bearer"):
            g.user = userid_from_token(request.headers["Authorization"].split(" ")[1])
            g.token = request.headers["Authorization"].split(" ")[1]
    except KeyError:
        return True

    return True


def validate_decorate(request):
    if request.method != "OPTIONS":
        is_request_valid, error_message = validate_request(request)
        if not is_request_valid:
            abort(401, error_message)
        else:
            g.user = userid_from_token(request.headers["Authorization"].split(" ")[1])
            g.token = request.headers["Authorization"].split(" ")[1]
        pass

    pass


def validate_request(request):
    authorization = request.headers.get("Authorization")

    if not authorization:
        return False, "Missing Authorization header"

    if not authorization.startswith("Bearer"):
        abort(400)
    else:
        token = authorization.split(" ")[1]
        try:
            token_decoded = decode_token(token)
            return True, ""
        except (JWTError, ExpiredSignatureError, JWTClaimsError) as e:
            return False, str(e)


def decode_token(token):
    """Decode and validate a Keycloak JWT token.

    Uses python-jose directly for JWT verification. The public key is
    fetched once from Keycloak via python-keycloak and cached globally.
    """
    global KEYCLOAK_REALM_PUBLIC_KEY

    if KEYCLOAK_REALM_PUBLIC_KEY is None:
        KEYCLOAK_REALM_PUBLIC_KEY = (
            "-----BEGIN PUBLIC KEY-----\n"
            + oidc_client.public_key()
            + "\n-----END PUBLIC KEY-----"
        )

    from jose import jwt as jose_jwt

    # Verify signature & expiration, skip audience check
    return jose_jwt.decode(
        token,
        KEYCLOAK_REALM_PUBLIC_KEY,
        algorithms=["RS256"],
        options={"verify_signature": True, "verify_exp": True, "verify_aud": False},
    )


def userid_from_token(token):

    token_decoded = decode_token(token)

    id = token_decoded["sub"]

    return id


def adjust_label_positions(x_positions, base_offset, min_distance=0.05):
    """Adjust vertical offsets for overlapping labels by alternating above/below"""
    n = len(x_positions)
    y_offsets = [base_offset] * n

    # Sort points by x position and get indices
    idx_sorted = np.argsort(x_positions)
    x_sorted = x_positions[idx_sorted]

    # Find groups of overlapping points
    current_group = []
    groups = []

    for i in range(n):
        if (
            not current_group
            or abs(x_sorted[i] - x_sorted[current_group[-1]]) < min_distance
        ):
            current_group.append(i)
        else:
            if len(current_group) > 1:
                groups.append(current_group)
            current_group = [i]

    if len(current_group) > 1:
        groups.append(current_group)

    # Adjust offsets for each group
    for group in groups:
        for i, idx in enumerate(group):
            real_idx = idx_sorted[idx]
            if i % 2 == 0:
                y_offsets[real_idx] = base_offset  # Keep original offset
            else:
                y_offsets[real_idx] = -base_offset  # Flip offset

    return y_offsets


def setup_id_query_param():
    """``(setup_id, error_response)`` for the optional ``?setup_id=`` filter:
    a value that is not an integer is a 400, not a silently ignored filter."""
    raw = request.args.get("setup_id")
    if raw is None or raw == "":
        return None, None
    try:
        return int(raw), None
    except ValueError:
        return None, (jsonify({"error": "setup_id must be an integer"}), 400)
