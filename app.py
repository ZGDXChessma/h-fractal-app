import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from io import BytesIO

# H-Fractal Generation
class HFractal:
    def __init__(self):
        self.lines = []
    
    def draw_h(self, x, y, length, angle, depth, max_depth):
        """Recursively draw H-fractal"""
        if depth > max_depth:
            return
        
        # Calculate angle in radians
        rad = np.radians(angle)
        cos_a = np.cos(rad)
        sin_a = np.sin(rad)
        
        # Half length for positioning
        half_len = length / 2
        
        # Calculate the four corner points of the H (positioned symmetrically around center)
        # Top-left corner
        tl_x = x - half_len * cos_a - half_len * sin_a
        tl_y = y - half_len * sin_a + half_len * cos_a
        
        # Top-right corner
        tr_x = x + half_len * cos_a - half_len * sin_a
        tr_y = y + half_len * sin_a + half_len * cos_a
        
        # Bottom-left corner
        bl_x = x - half_len * cos_a + half_len * sin_a
        bl_y = y - half_len * sin_a - half_len * cos_a
        
        # Bottom-right corner
        br_x = x + half_len * cos_a + half_len * sin_a
        br_y = y + half_len * sin_a - half_len * cos_a
        
        # Draw the three lines of the H
        # Left vertical line (top-left to bottom-left)
        self.lines.append([(tl_x, tl_y), (bl_x, bl_y)])
        
        # Right vertical line (top-right to bottom-right)
        self.lines.append([(tr_x, tr_y), (br_x, br_y)])
        
        # Horizontal middle line (middle-left to middle-right)
        mid_left_x = (tl_x + bl_x) / 2
        mid_left_y = (tl_y + bl_y) / 2
        mid_right_x = (tr_x + br_x) / 2
        mid_right_y = (tr_y + br_y) / 2
        self.lines.append([(mid_left_x, mid_left_y), (mid_right_x, mid_right_y)])
        
        # Recursive calls for the four corners with half the length
        new_length = length / 2
        
        # Top left corner
        self.draw_h(tl_x, tl_y, new_length, angle, depth + 1, max_depth)
        # Top right corner
        self.draw_h(tr_x, tr_y, new_length, angle, depth + 1, max_depth)
        # Bottom left corner
        self.draw_h(bl_x, bl_y, new_length, angle, depth + 1, max_depth)
        # Bottom right corner
        self.draw_h(br_x, br_y, new_length, angle, depth + 1, max_depth)
    
    def generate(self, x=0, y=0, length=1, angle=0, depth=0):
        """Generate H-fractal"""
        self.lines = []
        self.draw_h(x, y, length, angle, 0, depth)
        return self.lines
    
    def get_points(self, samples_per_line=50):
        """Get sampled points along all line segments in the fractal"""
        points = []
        for line in self.lines:
            x1, y1 = line[0]
            x2, y2 = line[1]
            
            # Sample points along the line segment
            t = np.linspace(0, 1, samples_per_line)
            x_samples = x1 + t * (x2 - x1)
            y_samples = y1 + t * (y2 - y1)
            
            for i in range(len(t)):
                points.append((x_samples[i], y_samples[i]))
        
        return np.array(points)


def box_counting_dimension(points, min_box_size=None, max_box_size=None, num_boxes=15):
    """
    Calculate fractal dimension using box-counting method
    
    Args:
        points: Array of (x, y) coordinates
        min_box_size: Minimum box size (default: auto)
        max_box_size: Maximum box size (default: auto)
        num_boxes: Number of different box sizes to try
    
    Returns:
        dimension: Estimated fractal dimension
        box_sizes: Array of box sizes used
        counts: Array of box counts for each size
    """
    if len(points) == 0:
        return 0, np.array([]), np.array([])
    
    # Get bounds
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    
    # Calculate range
    x_range = x_max - x_min
    y_range = y_max - y_min
    max_range = max(x_range, y_range)
    
    if max_range == 0:
        return 0, np.array([]), np.array([])
    
    # Set box sizes
    if max_box_size is None:
        max_box_size = max_range
    if min_box_size is None:
        min_box_size = max_range / 100
    
    # Generate logarithmically spaced box sizes
    box_sizes = np.logspace(np.log10(min_box_size), np.log10(max_box_size), num_boxes)
    counts = []
    
    for box_size in box_sizes:
        # Count boxes containing at least one point
        occupied_boxes = set()
        
        for point in points:
            # Determine which box this point belongs to
            box_x = int((point[0] - x_min) / box_size)
            box_y = int((point[1] - y_min) / box_size)
            occupied_boxes.add((box_x, box_y))
        
        counts.append(len(occupied_boxes))
    
    counts = np.array(counts)
    
    # Calculate dimension using linear regression on log-log plot
    # N(ε) ∝ ε^(-D) => log(N) = -D * log(ε) + const
    log_sizes = np.log(box_sizes)
    log_counts = np.log(counts)
    
    # Remove any invalid values
    valid_idx = np.isfinite(log_sizes) & np.isfinite(log_counts)
    if valid_idx.sum() < 2:
        return 0, box_sizes, counts
    
    # Linear regression
    coeffs = np.polyfit(log_sizes[valid_idx], log_counts[valid_idx], 1)
    dimension = -coeffs[0]
    
    return dimension, box_sizes, counts


def plot_fractal(lines, line_width=0.5, color='blue'):
    """Plot the H-fractal"""
    fig, ax = plt.subplots(figsize=(10, 10))
    
    for line in lines:
        x_vals = [line[0][0], line[1][0]]
        y_vals = [line[0][1], line[1][1]]
        ax.plot(x_vals, y_vals, color=color, linewidth=line_width)
    
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('H-Fractal')
    
    return fig


def plot_box_counting(box_sizes, counts, dimension):
    """Plot box-counting analysis"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Log-log plot
    ax1.loglog(box_sizes, counts, 'o-', markersize=8, linewidth=2, label='Data')
    
    # Fit line
    log_sizes = np.log(box_sizes)
    log_counts = np.log(counts)
    valid_idx = np.isfinite(log_sizes) & np.isfinite(log_counts)
    
    if valid_idx.sum() >= 2:
        coeffs = np.polyfit(log_sizes[valid_idx], log_counts[valid_idx], 1)
        fit_line = np.exp(coeffs[1]) * box_sizes ** coeffs[0]
        ax1.loglog(box_sizes, fit_line, '--', linewidth=2, 
                   label=f'Fit: slope = {-coeffs[0]:.3f}')
    
    ax1.set_xlabel('Box Size (ε)', fontsize=12)
    ax1.set_ylabel('Number of Boxes N(ε)', fontsize=12)
    ax1.set_title('Box-Counting Analysis (Log-Log Plot)', fontsize=13)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Regular plot
    ax2.plot(box_sizes, counts, 'o-', markersize=8, linewidth=2, color='green')
    ax2.set_xlabel('Box Size (ε)', fontsize=12)
    ax2.set_ylabel('Number of Boxes N(ε)', fontsize=12)
    ax2.set_title('Box-Counting Analysis (Linear Scale)', fontsize=13)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# Streamlit UI
st.set_page_config(page_title="H-Fractal Generator", layout="wide")

st.title("🔷 H-Fractal Generator & Dimension Calculator")
st.markdown("""
This application generates the **H-fractal** - a recursive fractal pattern where each H shape 
is replaced by four smaller H shapes at its corners. The fractal dimension is calculated using 
the **box-counting method**.
""")

# Sidebar controls
st.sidebar.header("⚙️ Fractal Parameters")

recursion_depth = st.sidebar.slider(
    "Recursion Depth",
    min_value=0,
    max_value=6,
    value=3,
    help="Higher values create more detailed fractals but take longer to compute"
)

initial_length = st.sidebar.slider(
    "Initial Length",
    min_value=0.5,
    max_value=3.0,
    value=1.0,
    step=0.1,
    help="Size of the initial H shape"
)

angle = st.sidebar.slider(
    "Rotation Angle (degrees)",
    min_value=0,
    max_value=90,
    value=0,
    step=5,
    help="Rotate the entire fractal"
)

line_width = st.sidebar.slider(
    "Line Width",
    min_value=0.1,
    max_value=3.0,
    value=0.5,
    step=0.1,
    help="Thickness of the fractal lines"
)

color = st.sidebar.selectbox(
    "Fractal Color",
    options=['blue', 'red', 'green', 'purple', 'orange', 'black'],
    index=0
)

st.sidebar.header("📊 Dimension Calculation")

num_boxes = st.sidebar.slider(
    "Number of Box Sizes",
    min_value=5,
    max_value=30,
    value=15,
    help="More box sizes give more accurate dimension estimates"
)

# Generate button
if st.sidebar.button("🎨 Generate Fractal", type="primary"):
    st.session_state.generate = True

# Initialize session state
if 'generate' not in st.session_state:
    st.session_state.generate = False

# Main content
if st.session_state.generate or recursion_depth == 0:
    with st.spinner("Generating H-fractal..."):
        # Generate fractal
        fractal = HFractal()
        lines = fractal.generate(x=0, y=0, length=initial_length, angle=angle, depth=recursion_depth)
        points = fractal.get_points()
        
        # Calculate fractal dimension
        dimension, box_sizes, counts = box_counting_dimension(points, num_boxes=num_boxes)
        
        # Display results
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Recursion Depth", recursion_depth)
        
        with col2:
            st.metric("Total Lines", len(lines))
        
        with col3:
            st.metric("Fractal Dimension", f"{dimension:.4f}")
        
        # Theoretical dimension
        st.info(f"""
        **Theoretical Fractal Dimension of H-Fractal**: ~2.0  
        The H-fractal has a theoretical dimension of 2 because at each iteration, 
        the pattern is scaled by 1/2 and produces 4 copies (log(4)/log(2) = 2).
        
        **Calculated Dimension**: {dimension:.4f}  
        (May vary due to finite iterations and numerical approximation)
        """)
        
        # Display fractal
        st.subheader("H-Fractal Visualization")
        fig = plot_fractal(lines, line_width=line_width, color=color)
        st.pyplot(fig)
        plt.close(fig)
        
        # Display box-counting analysis
        st.subheader("Box-Counting Dimension Analysis")
        st.markdown("""
        The **box-counting method** estimates fractal dimension by counting how many boxes 
        of size ε are needed to cover the fractal. The dimension D is found from: N(ε) ∝ ε^(-D)
        """)
        
        if len(box_sizes) > 0 and len(counts) > 0:
            fig_box = plot_box_counting(box_sizes, counts, dimension)
            st.pyplot(fig_box)
            plt.close(fig_box)
        else:
            st.warning("Unable to perform box-counting analysis with current parameters.")

else:
    st.info("👈 Adjust the parameters in the sidebar and click **Generate Fractal** to begin!")
    
    # Show example
    st.subheader("What is an H-Fractal?")
    st.markdown("""
    The H-fractal is a self-similar fractal pattern constructed by recursively replacing 
    each H shape with four smaller H shapes positioned at the corners of the original H.
    
    **Properties:**
    - Self-similar at different scales
    - Theoretical fractal dimension of 2
    - Demonstrates recursive geometric patterns
    - Each iteration quadruples the number of line segments
    
    Click **Generate Fractal** to see it in action!
    """)
