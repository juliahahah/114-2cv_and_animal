# HW1 — 軟體模擬 (Soft-body Simulation) 詳細實作指南

## 目錄

- [環境建置與執行](#環境建置與執行)
- [整體架構概覽](#整體架構概覽)
- [實作順序與步驟](#實作順序與步驟)
  - [TODO#1: 修改學號](#todo1-修改學號)
  - [TODO#2: 計算內力 (10%)](#todo2-計算內力-10)
  - [TODO#3: 地面碰撞處理 (20%)](#todo3-地面碰撞處理-20)
  - [TODO#4-1: Explicit Euler 積分器 (5%)](#todo4-1-explicit-euler-積分器-5)
  - [TODO#4-2: Implicit Euler 積分器 (5%)](#todo4-2-implicit-euler-積分器-5)
  - [TODO#4-3: Position-Based Dynamic 積分器 (40%)](#todo4-3-position-based-dynamic-積分器-40)
  - [TODO#Bonus: Runge-Kutta 4th 積分器 (15%)](#todobonus-runge-kutta-4th-積分器-15)
- [評分標準](#評分標準)
- [繳交格式](#繳交格式)
- [注意事項](#注意事項)

---

## 環境建置與執行

### Windows
```bash
cd hw1_student_id/build
cmake ..
cmake --build ./ --config Release
./Release/main.exe
```

### Linux
```bash
cd hw1_student_id/build
cmake ..
make
./main
```

---

## 整體架構概覽

### 核心資料結構

| 類別 | 檔案 | 說明 |
|---|---|---|
| `Particle` | `particle.h/cpp` | 粒子，擁有 mass、position、pred_position、velocity、force |
| `Spring` | `spring.h/cpp` | 彈簧，連接兩粒子，有 restLength、springCoef、damperCoef、type |
| `Jelly` | `jelly.h/cpp` | 果凍體，由 10×10×10 = 1000 個粒子組成的立方體 |
| `Terrain` | `terrain.h/cpp` | 地形（平面），處理碰撞 |
| `MassSpringSystem` | `massSpringSystem.h/cpp` | 質點彈簧系統，管理所有 jelly、terrain、integrator |
| `Integrator` | `integrator.h/cpp` | 積分器，負責更新粒子位置與速度 |

### Particle 重要 API
```cpp
// getter
float getMass() const;
Eigen::Vector3f getPosition() const;
Eigen::Vector3f getVelocity() const;
Eigen::Vector3f getAcceleration() const;  // = force / mass
Eigen::Vector3f getForce() const;
Eigen::Vector3f getPredictedPosition() const;

// setter
void setPosition(const Eigen::Vector3f &_position);
void setVelocity(const Eigen::Vector3f &_velocity);
void setForce(const Eigen::Vector3f &_force);
void setPredictedPosition(const Eigen::Vector3f &_pred_position);

// method (累加)
void addPosition(const Eigen::Vector3f &_position);
void addVelocity(const Eigen::Vector3f &_velocity);
void addForce(const Eigen::Vector3f &_force);
```

### Spring 重要 API
```cpp
int getSpringStartID() const;      // 起始粒子 index
int getSpringEndID() const;        // 結束粒子 index
float getSpringRestLength() const; // 自然長度
float getSpringCoef() const;       // 彈簧係數 Ks
float getDamperCoef() const;       // 阻尼係數 Kd
SpringType getType();              // STRUCT / SHEAR / BENDING
```

### Jelly 重要 API
```cpp
int getParticleNum() const;                 // 粒子總數 (1000)
int getSpringNum() const;                   // 彈簧總數
Particle& getParticle(int particleIdx);     // 取得第 i 個粒子
Spring& getSpring(int springIdx);           // 取得第 i 個彈簧
```

### 模擬流程 (每個 time step)
```
MassSpringSystem::simulationOneTimeStep()
  └→ integrate()
       ├→ computeAllForce()
       │    ├→ jelly.addForceField(gravity)      // 加重力
       │    ├→ jelly.computeInternalForce()       // 計算內力 (TODO#2)
       │    └→ terrain->handleCollision(dt, jelly) // 處理碰撞 (TODO#3)
       └→ integrator->integrate(*this)             // 積分更新 (TODO#4)
```

### 預設參數值 (massSpringSystem.cpp)
- `deltaTime` = 0.001
- `springCoef` (Ks) = 2000.0
- `damperCoef` (Kd) = 60.0
- `gravity` = (0, -9.8, 0)
- `particleCountPerEdge` = 10
- `jellyLength` = 4

---

## 實作順序與步驟

> ⚠️ **請務必按照 TODO 編號順序實作**，因為後面的功能依賴前面的結果。

---

### TODO#1: 修改學號

**檔案**: `main.cpp` 第 33 行

把 `"WabbyWabbo"` 改成你的學號：
```cpp
constexpr const char* studentID = "你的學號";
```

視窗標題會顯示為 `Soft-body Simulation 你的學號`。  
**標題錯誤會扣 10%！**

---

### TODO#2: 計算內力 (10%)

需要實作 **3 個函式**，位於 `jelly.cpp`：

#### TODO#2-1: `computeSpringForce` — 彈簧力

**公式**：
```
Fs = -Ks * (|L| - restLength) * (L / |L|)
```
其中：
- `Ks` = `springCoef`（彈簧係數）
- `L` = `positionA - positionB`（A 指向 B 的方向向量）
- `|L|` = L 的長度（`L.norm()`）
- `restLength` = 彈簧自然長度
- `L / |L|` = 單位方向向量（`L.normalized()`）

**實作**：
```cpp
Eigen::Vector3f Jelly::computeSpringForce(const Eigen::Vector3f &positionA, const Eigen::Vector3f &positionB,
                                         const float springCoef, const float restLength) {
    Eigen::Vector3f L = positionA - positionB;
    float length = L.norm();
    if (length < 1e-8f) return Eigen::Vector3f::Zero();  // 避免除以零
    Eigen::Vector3f dir = L.normalized();
    return -springCoef * (length - restLength) * dir;
}
```

#### TODO#2-2: `computeDamperForce` — 阻尼力

**公式**：
```
Fd = -Kd * ( (Va - Vb) · (L / |L|) ) * (L / |L|)
```
其中：
- `Kd` = `damperCoef`（阻尼係數）
- `Va`, `Vb` = 兩端粒子的速度
- 先算相對速度在彈簧方向上的投影，再乘以方向

**實作**：
```cpp
Eigen::Vector3f Jelly::computeDamperForce(const Eigen::Vector3f &positionA, const Eigen::Vector3f &positionB,
                                         const Eigen::Vector3f &velocityA, const Eigen::Vector3f &velocityB,
                                         const float damperCoef) {
    Eigen::Vector3f L = positionA - positionB;
    float length = L.norm();
    if (length < 1e-8f) return Eigen::Vector3f::Zero();
    Eigen::Vector3f dir = L.normalized();
    float relativeVel = (velocityA - velocityB).dot(dir);
    return -damperCoef * relativeVel * dir;
}
```

#### TODO#2-3: `computeInternalForce` — 組合內力

遍歷所有彈簧，對每條彈簧的兩端粒子施加力：
- 粒子 A 受到 `springForce + damperForce`
- 粒子 B 受到 `-(springForce + damperForce)`（反作用力）

**實作**：
```cpp
void Jelly::computeInternalForce() {
    for (int i = 0; i < getSpringNum(); i++) {
        Spring& spring = getSpring(i);
        int idA = spring.getSpringStartID();
        int idB = spring.getSpringEndID();
        Particle& pA = getParticle(idA);
        Particle& pB = getParticle(idB);

        Eigen::Vector3f posA = pA.getPosition();
        Eigen::Vector3f posB = pB.getPosition();
        Eigen::Vector3f velA = pA.getVelocity();
        Eigen::Vector3f velB = pB.getVelocity();

        Eigen::Vector3f springForce = computeSpringForce(posA, posB, spring.getSpringCoef(), spring.getSpringRestLength());
        Eigen::Vector3f damperForce = computeDamperForce(posA, posB, velA, velB, spring.getDamperCoef());

        Eigen::Vector3f totalForce = springForce + damperForce;
        pA.addForce(totalForce);
        pB.addForce(-totalForce);
    }
}
```

---

### TODO#3: 地面碰撞處理 (20%)

**檔案**: `terrain.cpp` — `PlaneTerrain::handleCollision`

#### 地面資訊
- 平面通過原點，繞 Z 軸旋轉了 -20 度
- 法向量已定義：`normal = (sin(20°), cos(20°), 0)` ≈ `(0.342, 0.940, 0)`
- 法向量朝上（指向果凍所在的那一側）

#### 碰撞偵測
對每一個粒子，計算粒子到平面的**有符號距離**：
```
d = (particle.position - planePosition) · normal
```
- 如果 `d < eEPSILON`（= 0.01），表示粒子穿透或接觸平面

#### 碰撞響應
當碰撞發生時，需要：

**1. 修正位置**（把粒子推回平面上方）：
```
particle.position += (eEPSILON - d) * normal
```

**2. 修正速度**（分解為法向分量和切向分量）：
```
Vn = (V · normal) * normal        // 法向速度
Vt = V - Vn                       // 切向速度
```

- 如果法向速度朝向平面（`V · normal < 0`）：
```
V_new = -coefResist * Vn + (1 - coefFriction) * Vt
```
  - `coefResist = 0.8` — 彈性恢復係數（法向反彈）
  - `coefFriction = 0.5` — 摩擦係數（切向衰減）

**3. 施加接觸力**（防止粒子繼續穿透）：
- 如果粒子受到朝向平面的力（`F · normal < 0`），需要加一個反向的法向力：
```
Fn = (F · normal) * normal
if (Fn · normal < 0)
    particle.addForce(-Fn)  // 抵消穿透力
```

#### 虛擬碼
```cpp
void PlaneTerrain::handleCollision(const float delta_T, Jelly& jelly) {
    constexpr float eEPSILON = 0.01f;
    constexpr float coefResist = 0.8f;
    constexpr float coefFriction = 0.5f;

    for (int i = 0; i < jelly.getParticleNum(); i++) {
        Particle& p = jelly.getParticle(i);
        Eigen::Vector3f pos = p.getPosition();
        Eigen::Vector3f vel = p.getVelocity();

        float dist = (pos - position).dot(normal);

        if (dist < eEPSILON) {
            // 修正位置
            p.setPosition(pos + (eEPSILON - dist) * normal);

            // 修正速度
            float vn_scalar = vel.dot(normal);
            if (vn_scalar < 0) {
                Eigen::Vector3f Vn = vn_scalar * normal;
                Eigen::Vector3f Vt = vel - Vn;
                p.setVelocity(-coefResist * Vn + (1.0f - coefFriction) * Vt);
            }

            // 接觸力
            Eigen::Vector3f force = p.getForce();
            float fn = force.dot(normal);
            if (fn < 0) {
                p.addForce(-fn * normal);
            }
        }
    }
}
```

---

### TODO#4-1: Explicit Euler 積分器 (5%)

**檔案**: `integrator.cpp` — `ExplicitEulerIntegrator::integrate`

#### 公式
```
X(n+1) = X(n) + dt * V(n)
V(n+1) = V(n) + dt * A(n)
```

#### 注意事項
- **先更新位置，再更新速度**（使用當前的 V 和 A）
- 最後要清除所有粒子的力（`setForce(Zero)`)

#### 實作
```cpp
void ExplicitEulerIntegrator::integrate(MassSpringSystem& particleSystem) {
    float dt = particleSystem.deltaTime;

    for (int jellyIdx = 0; jellyIdx < particleSystem.jellyCount; jellyIdx++) {
        Jelly& jelly = particleSystem.jellies[jellyIdx];
        for (int i = 0; i < jelly.getParticleNum(); i++) {
            Particle& p = jelly.getParticle(i);
            Eigen::Vector3f pos = p.getPosition();
            Eigen::Vector3f vel = p.getVelocity();
            Eigen::Vector3f acc = p.getAcceleration();  // = force / mass

            p.setPosition(pos + dt * vel);
            p.setVelocity(vel + dt * acc);
            p.setForce(Eigen::Vector3f::Zero());
        }
    }
}
```

---

### TODO#4-2: Implicit Euler 積分器 (5%)

**檔案**: `integrator.cpp` — `ImplicitEulerIntegrator::integrate`

#### 公式
Implicit Euler 使用 **下一個時刻的加速度** 來更新，但因為無法直接求解，所以用以下近似法：

1. **備份**原始狀態（position, velocity, force）
2. **用 Explicit Euler 先算一步**，得到預估的 X(n+1), V(n+1)
3. **重新計算力**：以預估位置/速度重新呼叫 `computeJellyForce`，得到 A(n+1)
4. **用 A(n+1) 回到原始狀態做更新**：
```
V(n+1) = V(n) + dt * A(n+1)
X(n+1) = X(n) + dt * V(n+1)
```
5. 清除力

#### 實作
```cpp
void ImplicitEulerIntegrator::integrate(MassSpringSystem& particleSystem) {
    float dt = particleSystem.deltaTime;

    for (int jellyIdx = 0; jellyIdx < particleSystem.jellyCount; jellyIdx++) {
        Jelly& jelly = particleSystem.jellies[jellyIdx];
        int n = jelly.getParticleNum();

        // 1. 備份原始狀態
        std::vector<Eigen::Vector3f> origPos(n), origVel(n), origForce(n);
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            origPos[i] = p.getPosition();
            origVel[i] = p.getVelocity();
            origForce[i] = p.getForce();
        }

        // 2. Explicit Euler 預估
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            p.setPosition(origPos[i] + dt * origVel[i]);
            p.setVelocity(origVel[i] + dt * p.getAcceleration());
            p.setForce(Eigen::Vector3f::Zero());
        }

        // 3. 重新計算力
        particleSystem.computeJellyForce(jelly);

        // 4. 用新的 A(n+1) 更新
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            Eigen::Vector3f newAcc = p.getAcceleration();
            Eigen::Vector3f newVel = origVel[i] + dt * newAcc;
            p.setVelocity(newVel);
            p.setPosition(origPos[i] + dt * newVel);
            p.setForce(Eigen::Vector3f::Zero());
        }
    }
}
```

---

### TODO#4-3: Position-Based Dynamic 積分器 (40%)

**檔案**: `integrator.cpp` — `PositionBasedDynamicIntegrator::integrate`

這是本次作業**分數最重的部分**。PBD 不走傳統力學積分，而是直接操作位置來滿足約束。

#### 完整流程 (3 大步驟)

##### Step 1: 預測 (Prediction)

跟 Explicit Euler 一樣，但用 `setPredictedPosition` 而不是 `setPosition`：
```cpp
for each particle p:
    vel_new = p.velocity + dt * p.acceleration
    p.setVelocity(vel_new)
    p.setPredictedPosition(p.position + dt * vel_new)
    p.setForce(Zero)
```

##### Step 2: 約束投影 (Constraint Projection)

重複 `solverIterations` 次（預設 4 次）：

**A. 地形約束（Terrain Constraint）**：
- 跟 TODO#3 的碰撞類似，但操作的是 `predictedPosition`
- 如果 predictedPosition 低於平面，將其推回：
```cpp
dist = (predictedPos - planePosition) · planeNormal
if (dist < eEPSILON):
    predictedPos += (eEPSILON - dist) * planeNormal
    p.setPredictedPosition(predictedPos)
```

**B. 自碰撞約束（Self Collision / Distance Constraint）**：
- 遍歷每個粒子的**鄰居**（透過彈簧連接的粒子）
- `minDistance` 和 `maxDistance` 取決於 jelly 的 cell size：
```cpp
float cellSize = jelly.getLength() / (jelly.getNumAtEdge() - 1);
float minDistance = cellSize * 0.9f;  // 太近的閾值
float maxDistance = cellSize * 1.1f;  // 太遠的閾值（只對 struct spring 有效）
```
- 如果兩粒子太近（`dist < minDistance`）→ 推開
- 如果兩粒子太遠（`dist > maxDistance`，只針對 structural spring）→ 拉近
- **對稱更新**：兩個粒子各移動一半
```cpp
for each spring:
    posA = pA.getPredictedPosition()
    posB = pB.getPredictedPosition()
    diff = posA - posB
    dist = diff.norm()

    if (dist < minDistance):
        correction = (minDistance - dist) / 2.0 * diff.normalized()
        pA.setPredictedPosition(posA + correction)
        pB.setPredictedPosition(posB - correction)
    else if (dist > maxDistance && spring is STRUCT):
        correction = (dist - maxDistance) / 2.0 * diff.normalized()
        pA.setPredictedPosition(posA - correction)
        pB.setPredictedPosition(posB + correction)
```

##### Step 3: 速度與位置更新 + XSPH

**3a. 根據約束後位置更新速度和位置**：
```cpp
for each particle p:
    p.setVelocity((p.getPredictedPosition() - p.getPosition()) / dt)
    p.setPosition(p.getPredictedPosition())
```

**3b. XSPH 速度修正**（讓相鄰粒子速度更平滑）：
```cpp
xsphFactor = 0.1

for each particle p:
    weight_sum = 0
    velocity_correction = (0, 0, 0)

    for each neighbor q (透過彈簧連接的粒子):
        w = 1.0 / distance(p, q)
        weight_sum += w
        velocity_correction += w * (q.velocity - p.velocity)

    if (weight_sum > 0):
        p.velocity += xsphFactor * velocity_correction / weight_sum
```

> **注意**: XSPH 需要先把所有粒子的速度備份，否則更新順序會影響結果。

#### 完整虛擬碼
```cpp
void PositionBasedDynamicIntegrator::integrate(MassSpringSystem& particleSystem) {
    const float dt = particleSystem.deltaTime;
    const int solverIterations = 4;
    const float xsphFactor = 0.1f;

    for (int jellyIdx = 0; jellyIdx < particleSystem.jellyCount; jellyIdx++) {
        Jelly& jelly = particleSystem.jellies[jellyIdx];
        int n = jelly.getParticleNum();

        // === Step 1: Prediction ===
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            Eigen::Vector3f newVel = p.getVelocity() + dt * p.getAcceleration();
            p.setVelocity(newVel);
            p.setPredictedPosition(p.getPosition() + dt * newVel);
            p.setForce(Eigen::Vector3f::Zero());
        }

        // === Step 2: Constraint Projection ===
        float cellSize = jelly.getLength() / (jelly.getNumAtEdge() - 1);
        float minDist = cellSize * 0.9f;
        float maxDist = cellSize * 1.1f;

        for (int iter = 0; iter < solverIterations; iter++) {
            // 2a. Terrain constraint
            // (用 predictedPosition 做碰撞，類似 TODO#3)
            // ...

            // 2b. Self collision (distance constraints)
            for (int s = 0; s < jelly.getSpringNum(); s++) {
                // 取得兩端粒子的 predictedPosition
                // 判斷距離，太近就推開，太遠(struct)就拉近
                // ...
            }
        }

        // === Step 3: Velocity & Position Update ===
        // 3a. 更新速度和位置
        std::vector<Eigen::Vector3f> velocities(n);
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            Eigen::Vector3f newVel = (p.getPredictedPosition() - p.getPosition()) / dt;
            p.setVelocity(newVel);
            p.setPosition(p.getPredictedPosition());
            velocities[i] = newVel;
        }

        // 3b. XSPH
        // 遍歷所有彈簧找鄰居關係，計算加權速度修正
        // ...
    }
}
```

---

### TODO#Bonus: Runge-Kutta 4th 積分器 (15%)

**檔案**: `integrator.cpp` — `RungeKuttaFourthIntegrator::integrate`

#### 公式
RK4 計算四個斜率 k1~k4，加權平均得到更精確的結果：

```
k1 = f(t_n, y_n)
k2 = f(t_n + dt/2, y_n + dt/2 * k1)
k3 = f(t_n + dt/2, y_n + dt/2 * k2)
k4 = f(t_n + dt, y_n + dt * k3)

y(n+1) = y_n + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
```

其中 `y = (position, velocity)`，`f` 就是 `(velocity, acceleration)`。

#### 步驟

1. **備份**原始 position、velocity、force
2. **計算 k1**：用原始狀態的 velocity 和 acceleration
3. **算 k2**：
   - 把所有粒子移到 `pos + dt/2 * k1_vel`, `vel + dt/2 * k1_acc`
   - 重新 `computeJellyForce`，取得新的 acceleration 作為 k2
4. **算 k3**：
   - 把所有粒子移到 `pos + dt/2 * k2_vel`, `vel + dt/2 * k2_acc`
   - 重新 `computeJellyForce`，取得 k3
5. **算 k4**：
   - 把所有粒子移到 `pos + dt * k3_vel`, `vel + dt * k3_acc`
   - 重新 `computeJellyForce`，取得 k4
6. **最終更新**：
```
pos_new = origPos + (dt/6) * (k1_vel + 2*k2_vel + 2*k3_vel + k4_vel)
vel_new = origVel + (dt/6) * (k1_acc + 2*k2_acc + 2*k3_acc + k4_acc)
```
7. 清除力

---

## 評分標準

| 項目 | 分數 | 備註 |
|---|---|---|
| 視窗標題含學號 | 0% | 錯誤扣 10% |
| 計算內力 (TODO#2) | 10% | springForce + damperForce |
| 地面碰撞 (TODO#3) | 20% | 位置修正 + 速度反射 + 接觸力 |
| Explicit Euler (TODO#4-1) | 5% | 最簡單，先做這個驗證碰撞 |
| Implicit Euler (TODO#4-2) | 5% | 備份→預估→重算力→更新 |
| PBD (TODO#4-3) | 40% | 預測→約束投影→XSPH |
| 報告 | 20% | 實作說明 + 積分器比較 + 參數效果 |
| Bonus: RK4 | 15% | 四階 Runge-Kutta |

**滿分 = 100% + 15% Bonus**

---

## 繳交格式

壓縮成 `hw1_<學號>.zip`，解壓後結構為：
```
hw1_<學號>/
    src/                          ← 原始碼
    main.cpp
    video_<學號>.mp4              ← Demo 影片
    softsim_<學號>.exe            ← 執行檔 (Windows)
    report_<學號>.pdf             ← 報告
```

### 報告建議內容
1. **Implementation** — 每個 TODO 的實作方式
2. **Result & Discussion**
   - 不同積分器的差異與比較
   - 參數效果（springCoef, damperCoef, coefResist, coefFriction 等）
3. **Bonus**（如有實作 RK4）
4. **Conclusion**

---

## 注意事項

1. **按 TODO 順序實作**：先完成內力計算、碰撞，再做積分器
2. **建議先做 Explicit Euler**：它最簡單，可以用來驗證你的碰撞和內力是否正確
3. **PBD 用 `setPredictedPosition`**：不要用 `setPosition`，這是跟其他積分器最大的不同
4. **XSPH 要備份速度**：否則更新順序會影響結果
5. **deadline**: 2026/04/06 (一) 23:59，每遲交一天扣 10 分
6. 抄襲直接 0 分
7. 有問題請到 E3 論壇發問或寄信給所有 TA
