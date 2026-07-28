import pandas as pd
import matplotlib.pyplot as plt
import os

#path
log_dir = '/home/chel/rrm_ws/src/cv8_try/logs/'
joint_log_path = os.path.join(log_dir, 'cv8_try_joint_log.csv')
tool_log_path = os.path.join(log_dir, 'cv8_try_tool_log.csv')

def plot_joint_logs(path):
    """Визуализация графиков q, qd, qdd для одного или трех суставов"""
    """Vizualizacia q, qd, qdd pre """
    if not os.path.exists(path):
        print(f"Subor neexistuje: {path}")
        return

    print(f"Nacitanie loga klbov: {path}")
    df = pd.read_csv(path)

    # Проверка на пустой файл
    if df.empty:
        print("Subor je prazdny!")
        return

    t = df['t'].values

    # format: t, q_i, qd_i, qdd_i i=(1;7)
    joint_ids = sorted({
        int(col.split('_j')[1])
        for col in df.columns
        if col.startswith('q_j')
    })

    if joint_ids:
        joint_ids = joint_ids[:3]
        fig, axs = plt.subplots(len(joint_ids), 1, figsize=(10, 10), sharex=True)
        if len(joint_ids) == 1:
            axs = [axs]
        fig.suptitle('analyza pohybu klbov', fontsize=16)

        for i, joint_id in enumerate(joint_ids):
            q_col = f'q_j{joint_id}'
            qd_col = f'qd_j{joint_id}'
            qdd_col = f'qdd_j{joint_id}'

            axs[i].plot(t, df[q_col].values, color='tab:red', label=f'joint {joint_id}: q')
            axs[i].plot(t, df[qd_col].values, color='tab:purple', label=f'joint {joint_id}: qd')
            axs[i].plot(t, df[qdd_col].values, color='tab:green', label=f'joint {joint_id}: qdd')
            axs[i].set_ylabel('rad / rad/s / rad/s²')
            axs[i].grid(True, linestyle='--')
            axs[i].legend(loc='upper right')

        axs[-1].set_xlabel('Cas [s]')
    else:
        # старый формат: t,q,qd,qdd
        fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        fig.suptitle('analyza pohyba vybraneho klbu', fontsize=16)

        q = df['q'].values
        qd = df['qd'].values
        qdd = df['qdd'].values

        axs[0].plot(t, q, color='blue', label='pozicia (q)')
        axs[0].set_ylabel('uhol [rad]')
        axs[0].grid(True, linestyle='--')
        axs[0].legend(loc='upper right')

        axs[1].plot(t, qd, color='red', label='rychlost (qd)')
        axs[1].set_ylabel('rad/s')
        axs[1].grid(True, linestyle='--')
        axs[1].legend(loc='upper right')

        axs[2].plot(t, qdd, color='green', label='zrychlenie (qdd)')
        axs[2].set_ylabel('rad/s²')
        axs[2].set_xlabel('Cas [s]')
        axs[2].grid(True, linestyle='--')
        axs[2].legend(loc='upper right')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

def plot_tool_logs(path):
    """3d EE trajektoria"""
    if not os.path.exists(path):
        return

    print(f"Nacitanie logu: {path}")
    df = pd.read_csv(path)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    
    # Используем .values для осей X, Y, Z
    ax.plot(df['x'].values, df['y'].values, df['z'].values, 
            label='TCP Path', color='magenta', linewidth=2)

    ax.set_xlabel('X [м]')
    ax.set_ylabel('Y [м]')
    ax.set_zlabel('Z [м]')
    ax.set_title('3D EE Trajektoria')
    ax.set_box_aspect((1, 1, 1)) 
    plt.legend()

if __name__ == "__main__":
    plot_joint_logs(joint_log_path)
    plot_tool_logs(tool_log_path)
    
    if not os.path.exists(joint_log_path) and not os.path.exists(tool_log_path):
        print("Subory logov neexistuju.")
    else:
        print("Vizualizacia...")
        plt.show()