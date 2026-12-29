#pragma once

#include <array>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <yaml-cpp/yaml.h>

namespace flashmimic_mock_sdk
{

struct MotorCmd
{
    float q_ = 0.0f;
    float dq_ = 0.0f;
    float tau_ = 0.0f;
    float kp_ = 0.0f;
    float kd_ = 0.0f;

    float& q() { return q_; }
    float& dq() { return dq_; }
    float& tau() { return tau_; }
    float& kp() { return kp_; }
    float& kd() { return kd_; }
};

struct MotorState
{
    float q_ = 0.0f;
    float dq_ = 0.0f;

    float& q() { return q_; }
    float& dq() { return dq_; }
    float q() const { return q_; }
    float dq() const { return dq_; }
};

struct ImuState
{
    std::array<float, 4> quat_{1.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 3> gyro_{0.0f, 0.0f, 0.0f};

    std::array<float, 4>& quaternion() { return quat_; }
    const std::array<float, 4>& quaternion() const { return quat_; }
    std::array<float, 3>& gyroscope() { return gyro_; }
    const std::array<float, 3>& gyroscope() const { return gyro_; }
};

struct LowCmdMsg
{
    std::array<MotorCmd, 29> mc_{};
    std::array<MotorCmd, 29>& motor_cmd() { return mc_; }
};

struct LowCmdHolder
{
    LowCmdMsg msg_{};
};

struct LowStateMsg
{
    ImuState imu_{};
    std::array<MotorState, 29> ms_{};

    ImuState& imu_state() { return imu_; }
    const ImuState& imu_state() const { return imu_; }
    std::array<MotorState, 29>& motor_state() { return ms_; }
    const std::array<MotorState, 29>& motor_state() const { return ms_; }
};

struct LowStateHolder
{
    std::mutex mutex_;
    LowStateMsg msg_{};
};

struct FsmBiMap
{
    std::unordered_map<std::string, int> right{
        {"Passive", 0},
        {"FixStand", 1},
        {"Velocity", 2},
    };
};

}  // namespace flashmimic_mock_sdk

namespace param
{

inline YAML::Node config;
inline std::filesystem::path proj_dir;
inline std::vector<std::pair<std::function<bool()>, int>> mock_pre_registered_checks;

inline std::filesystem::path parser_policy_dir(const std::string& p)
{
    std::filesystem::path path(p);
    if (!path.is_absolute()) {
        path = proj_dir / path;
    }
    return path;
}

}  // namespace param

inline flashmimic_mock_sdk::FsmBiMap FSMStringMap;

// Matches official unitree_rl_lab FSMState/BaseState: explicitly non-virtual destructor.
class FSMState
{
public:
    FSMState(int, std::string)
        : registered_checks(param::mock_pre_registered_checks)
    {}
    ~FSMState() = default;

    virtual void enter() {}
    virtual void run() {}
    virtual void exit() {}

    std::vector<std::pair<std::function<bool()>, int>> registered_checks;
    flashmimic_mock_sdk::LowCmdHolder* lowcmd = nullptr;
    flashmimic_mock_sdk::LowStateHolder* lowstate = nullptr;
};

static_assert(!std::has_virtual_destructor_v<FSMState>,
              "Mock FSMState must preserve official unitree_rl_lab non-virtual destructor contract");

#define REGISTER_FSM(cls)
