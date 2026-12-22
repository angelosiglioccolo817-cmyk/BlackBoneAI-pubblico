import secrets

def generate_token():
    return secrets.token_hex(16)


def verify_request(request):
    if request.host != 'localhost' or request.headers.get('X-BlackBone-Token') != generate_token():
        return False
    return True