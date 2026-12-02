//
// Created by franka-emika on 22-4-28.
//

#ifndef SRC_FRICTIONTORQUE_H
#define SRC_FRICTIONTORQUE_H

#include "franka_model.h"

using namespace std;

Eigen::Vector7d Friction(const Eigen::Vector7d &dq);

#endif //SRC_FRICTIONTORQUE_H
