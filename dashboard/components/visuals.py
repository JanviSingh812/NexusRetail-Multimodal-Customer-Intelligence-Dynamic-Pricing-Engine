import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

# Premium Color Palette
COLORS = {
    "primary": "#6C63FF",    # Modern Violet
    "secondary": "#3F3D56",  # Charcoal
    "accent": "#FF6584",     # Soft Pink/Red
    "success": "#2E7D32",    # Deep Emerald Green
    "warning": "#EF6C00",    # Warm Amber
    "info": "#00838F",       # Sleek Teal
    "background": "#121212", # Dark Mode grey
    "paper": "#1E1E1E",      # Card background
    "text": "#E0E0E0",       # Off-white
    "grid": "#2D2D2D"        # Dark borders
}

def plot_funnel(funnel_data, price_adjustment=1.0):
    """
    Plots the Conversion Funnel.
    Aprice_adjustment is a multiplier from a slider.
    If price goes up, we simulate additional drop-offs at the 'detail' and 'cart' stages.
    """
    stages = [
        "1. Homepage Visits", 
        "2. Product Searches", 
        "3. Product Details", 
        "4. Added to Cart", 
        "5. Started Checkout", 
        "6. Purchased"
    ]
    
    # Base values
    base_values = [
        funnel_data["visited_home"],
        funnel_data["visited_search"],
        funnel_data["visited_detail"],
        funnel_data["added_to_cart"],
        funnel_data["started_checkout"],
        funnel_data["completed_purchase"]
    ]
    
    # Simulate elasticity on funnel drop-offs
    # Price increase reduces detail -> cart conversion and cart -> checkout conversion
    adjusted_values = list(base_values)
    if price_adjustment != 1.0:
        # Simple elasticity multiplier: e.g. price up by 20% (1.2) reduces conversion by 30%
        # Let's say elasticity factor is -1.5
        drop_factor = max(0.2, min(2.0, 1.0 - (price_adjustment - 1.0) * 1.5))
        
        adjusted_values[3] = int(adjusted_values[2] * (base_values[3] / base_values[2]) * drop_factor)
        adjusted_values[4] = int(adjusted_values[3] * (base_values[4] / base_values[3]) * max(0.4, drop_factor * 0.9))
        adjusted_values[5] = int(adjusted_values[4] * (base_values[5] / base_values[4]) * max(0.4, drop_factor * 0.8))
        
        # Keep values strictly decreasing/bound
        for i in range(1, len(adjusted_values)):
            adjusted_values[i] = min(adjusted_values[i], adjusted_values[i-1])
            
    fig = go.Figure(go.Funnel(
        y=stages,
        x=adjusted_values,
        textposition="inside",
        textinfo="value+percent initial",
        marker={"color": [COLORS["primary"], "#5552D9", "#403EB2", "#2B2A8C", COLORS["accent"], "#D9365E"]}
    ))
    
    fig.update_layout(
        title={
            "text": "User Conversion Funnel & Price Elasticity Simulation",
            "y":0.95, "x":0.5, "xanchor": 'center', "yanchor": 'top'
        },
        font=dict(family="Outfit, Inter, sans-serif", color=COLORS["text"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=40, t=80, b=40)
    )
    return fig

def plot_cohort_heatmap(cohorts_response):
    """
    Plots the Cohort Retention Heatmap.
    """
    matrix_data = cohorts_response["retention_matrix"]
    df = pd.DataFrame(matrix_data)
    
    # Set cohort_month as index
    df = df.set_index("cohort_month")
    
    # Sort index
    df = df.sort_index()
    
    # Keep columns representing index months (e.g. 0, 1, 2...)
    # Ensure they are numeric columns for plotting
    df.columns = [int(float(col)) for col in df.columns]
    df = df.sort_index(axis=1)
    
    # Convert back to strings for display or keep numeric
    fig = px.imshow(
        df * 100, # Display as percentage
        labels=dict(x="Months Since Signup", y="Signup Cohort", color="Retention %"),
        x=df.columns,
        y=df.index,
        color_continuous_scale="Purples",
        aspect="auto",
        text_auto=".1f"
    )
    
    fig.update_layout(
        title={
            "text": "User Purchase Cohort Retention Matrix (%)",
            "y":0.95, "x":0.5, "xanchor": 'center', "yanchor": 'top'
        },
        font=dict(family="Outfit, Inter, sans-serif", color=COLORS["text"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        coloraxis_colorbar=dict(title="Retention %", ticksuffix="%")
    )
    return fig

def plot_elasticity_curve(all_options, max_rev_price, max_prof_price):
    """
    Plots simulated demand volume and revenue over different price/discount combinations.
    """
    df = pd.DataFrame(all_options)
    
    # Create figure with secondary y-axis
    fig = go.Figure()
    
    # Add Revenue Line
    fig.add_trace(go.Scatter(
        x=df["final_price"],
        y=df["revenue"],
        name="Predicted Daily Revenue ($)",
        line=dict(color=COLORS["primary"], width=4),
        mode="lines+markers"
    ))
    
    # Add Profit Line
    fig.add_trace(go.Scatter(
        x=df["final_price"],
        y=df["profit"],
        name="Predicted Daily Profit ($)",
        line=dict(color=COLORS["success"], width=3, dash="dash"),
        mode="lines+markers"
    ))
    
    # Add vertical line for Max Revenue Price
    fig.add_vline(
        x=max_rev_price, 
        line_width=2, 
        line_dash="dot", 
        line_color=COLORS["primary"],
        annotation_text="Max Revenue",
        annotation_position="top left"
    )
    
    # Add vertical line for Max Profit Price
    fig.add_vline(
        x=max_prof_price, 
        line_width=2, 
        line_dash="dot", 
        line_color=COLORS["success"],
        annotation_text="Max Profit",
        annotation_position="bottom right"
    )
    
    fig.update_layout(
        title={
            "text": "Revenue & Profit Optimization Curve (Price Elasticity simulation)",
            "y":0.95, "x":0.5, "xanchor": 'center', "yanchor": 'top'
        },
        xaxis_title="Final Price Offered ($)",
        yaxis_title="Estimated Revenue / Profit ($)",
        font=dict(family="Outfit, Inter, sans-serif", color=COLORS["text"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(30,30,30,0.5)"),
        xaxis=dict(gridcolor=COLORS["grid"]),
        yaxis=dict(gridcolor=COLORS["grid"])
    )
    return fig

def plot_sentiment_breakdown(neg_counts):
    """
    Plots negative reviews count breakdown per aspect.
    """
    aspects = [asp.replace("_", " ").title() for asp in neg_counts.keys()]
    counts = list(neg_counts.values())
    
    fig = go.Figure(go.Bar(
        x=counts,
        y=aspects,
        orientation="h",
        marker_color=COLORS["accent"],
        text=counts,
        textposition="outside"
    ))
    
    fig.update_layout(
        title={
            "text": "Volume of Identified Customer Issues by Aspect",
            "y":0.95, "x":0.5, "xanchor": 'center', "yanchor": 'top'
        },
        xaxis_title="Number of Negative Sentiments Labeled",
        yaxis_title="Aspect Detail",
        font=dict(family="Outfit, Inter, sans-serif", color=COLORS["text"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor=COLORS["grid"]),
        margin=dict(l=120, r=40, t=80, b=40)
    )
    return fig
