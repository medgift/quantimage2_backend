from flask import Blueprint, g, jsonify, make_response, request

from routes.utils import validate_decorate
from service import analysis_setups as service
from service.analysis_setups import SetupError

# Define blueprint
bp = Blueprint("analysis_setups", __name__)


@bp.before_request
def before_request():
    validate_decorate(request)


@bp.errorhandler(SetupError)
def handle_setup_error(error):
    return make_response(jsonify(error.to_dict()), error.status_code)


def _json_body():
    # NOTE: never log the body — it can carry patient IDs.
    return request.get_json(silent=True)


@bp.route("/analysis-setups/album/<album_id>", methods=["GET"])
def setups_by_album(album_id):
    return jsonify(service.list_by_album(album_id, g.user))


@bp.route("/analysis-setups/extraction/<int:extraction_id>", methods=["GET"])
def setups_by_extraction(extraction_id):
    return jsonify(service.list_by_extraction(extraction_id, g.user))


@bp.route("/analysis-setups/extraction/<int:extraction_id>", methods=["POST"])
def create_setup(extraction_id):
    setup = service.create_setup(extraction_id, _json_body(), g.user)
    return jsonify(setup.to_dict()), 201


@bp.route("/analysis-setups/<int:setup_id>", methods=["GET"])
def get_setup(setup_id):
    return jsonify(service.get_owned_setup(setup_id, g.user).to_dict())


@bp.route("/analysis-setups/<int:setup_id>", methods=["PATCH"])
def patch_setup(setup_id):
    setup = service.patch_setup(setup_id, _json_body(), g.user)
    return jsonify(setup.to_dict())


@bp.route("/analysis-setups/<int:setup_id>/lock", methods=["POST"])
def lock_setup(setup_id):
    setup, removed = service.lock_setup(setup_id, g.user)
    return jsonify({**setup.to_dict(), "removed_unlabelled_patients": removed})


@bp.route("/analysis-setups/<int:setup_id>/copy", methods=["POST"])
def copy_setup(setup_id):
    return jsonify(service.copy_setup(setup_id, _json_body(), g.user)), 201


@bp.route("/analysis-setups/<int:setup_id>", methods=["DELETE"])
def delete_setup(setup_id):
    # ?delete_outcome=true: also delete the outcome if no other setup uses it
    delete_outcome = request.args.get("delete_outcome", "").lower() in ("true", "1")
    return jsonify(service.delete_setup(setup_id, g.user, delete_outcome))
