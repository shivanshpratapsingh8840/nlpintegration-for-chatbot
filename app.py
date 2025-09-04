from nlp_processing import predict_intent, get_response

def handle_message(user_message):
    intent = predict_intent(user_message)
    response = get_response(intent)
    return response
