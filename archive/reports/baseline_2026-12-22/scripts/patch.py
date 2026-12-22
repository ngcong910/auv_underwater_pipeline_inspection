import sys
p=sys.argv[1]; s=open(p,encoding='utf-8').read()
anchor="        double k = g_cmd.stop.load() ? 0.0 :"
assert s.count(anchor)==1
probe=r'''
        if (const char* pc = std::getenv("MOLA_PROBE_CMD"); pc && base)
        {
            static std::ofstream pf(std::getenv("MOLA_PROBE_OUT"));
            static double pcmd[6]{}, pt0 = 0, pt1 = 0, nextT = 0; static int stab = 0; static bool init = false;
            Transform T = base->GetOTransform(); Scalar yw, pt, rl; T.getBasis().getEulerZYX(yw, pt, rl);
            Vector3 vb = T.getBasis().transpose() * base->GetLinearVelocity();
            Vector3 wb = T.getBasis().transpose() * base->GetAngularVelocity();
            if (!init)
            {
                init = true;
                std::sscanf(pc, "%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf", &pcmd[0],&pcmd[1],&pcmd[2],&pcmd[3],&pcmd[4],&pcmd[5],&pt0,&pt1);
                std::string sm = std::getenv("MOLA_PROBE_STAB"); stab = sm == "gt" ? 1 : sm == "ekf" ? 2 : 0;
                double mt = 0, vt = 0; Vector3 cg(0,0,0);
                for (int i = 0; i < 3; ++i)
                {
                    SolidEntity* L = i == 0 ? base : robot_->GetLink(i == 1 ? "LightR" : "LightL");
                    if (!L) continue;
                    Vector3 I = L->GetInertia(), AI = L->GetAugmentedInertia(), AM = L->GetAddedMass(), cb = L->GetCb();
                    Vector3 g = T.inverse() * L->GetCgTransform().getOrigin();
                    mt += L->GetMass(); vt += L->GetVolume(); cg += g * L->GetMass();
                    std::printf("[PROBE] link=%s m=%.4f V=%.6f I=(%.4f %.4f %.4f) Iaug=(%.4f %.4f %.4f) mAug=%.3f addM=(%.3f %.3f %.3f) CGinO=(%.5f %.5f %.5f) CBinCG=(%.5f %.5f %.5f)\n",
                        L->GetName().c_str(), L->GetMass(), L->GetVolume(), I.x(),I.y(),I.z(), AI.x(),AI.y(),AI.z(), L->GetAugmentedMass(), AM.x(),AM.y(),AM.z(), g.x(),g.y(),g.z(), cb.x(),cb.y(),cb.z());
                }
                cg /= mt;
                std::printf("[PROBE] total m=%.4f V=%.6f CG=(%.5f %.5f %.5f)\n", mt, vt, cg.x(),cg.y(),cg.z());
                pf << "t,x,y,z,roll,pitch,yaw,vx,vy,vz,wx,wy,wz,ekf_roll,ekf_pitch,ekf_yaw,u0,u1,u2,u3,u4,u5,u6,u7,f0,f1,f2,f3,f4,f5,f6,f7,Fbz\n";
            }
            double pcv[6]{};
            if (t >= pt0 && t < pt1) for (int i = 0; i < 6; ++i) pcv[i] = pcmd[i];
            const auto& es = ekf_.State();
            if (stab)
            {
                double rr = stab == 1 ? double(rl) : es.roll, pp = stab == 1 ? double(pt) : es.pitch;
                double gx = stab == 1 ? double(wb.getX()) : lastImuGyro_[0], gy = stab == 1 ? double(wb.getY()) : lastImuGyro_[1];
                pcv[3] = std::clamp(-2.2 * rr - 0.7 * gx, -1.0, 1.0);
                pcv[4] = std::clamp(-2.2 * pp - 0.7 * gy, -1.0, 1.0);
            }
            auto pu = alloc_.Solve(pcv); lastThrCmd_ = pu;
            for (int i = 0; i < 8; ++i) if (thr_[i]) thr_[i]->SetSetpoint(pu[i]);
            if (t >= nextT)
            {
                nextT = t + 0.05;
                Vector3 a,b2,c2,d,e2,f2; base->GetHydrodynamicForces(a,b2,c2,d,e2,f2);
                pf << t << ',' << T.getOrigin().getX() << ',' << T.getOrigin().getY() << ',' << T.getOrigin().getZ() << ',' << rl << ',' << pt << ',' << yw << ','
                   << vb.getX() << ',' << vb.getY() << ',' << vb.getZ() << ',' << wb.getX() << ',' << wb.getY() << ',' << wb.getZ() << ',' << es.roll << ',' << es.pitch << ',' << es.yaw;
                for (int i = 0; i < 8; ++i) pf << ',' << pu[i];
                for (int i = 0; i < 8; ++i) pf << ',' << (thr_[i] ? thr_[i]->GetThrust() : 0);
                pf << ',' << a.getZ() << std::endl;
            }
            return;
        }

'''
s=s.replace(anchor,probe+anchor)
open(p,'w',encoding='utf-8',newline='\n').write(s)
