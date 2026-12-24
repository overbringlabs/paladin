#include "server-task.h"

#include "server-integration.h"

json server_task_result_chain::to_json() {
    return chain ? chain->response : json::object();
}

json server_task_result_error::to_json() {
    return format_error_response(err_msg, err_type);
}
